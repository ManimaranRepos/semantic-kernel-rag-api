using System.Text;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.ChatCompletion;
using Microsoft.SemanticKernel.Embeddings;

namespace SemanticKernelRag.Services;

/// <summary>
/// Orchestrates the Retrieval-Augmented Generation flow:
///   ingest  -> chunk + embed documents into the vector store
///   ask     -> embed the question, retrieve relevant chunks, and ask the LLM
///              to answer using ONLY those chunks (grounding / anti-hallucination).
/// </summary>
public sealed class RagService
{
    private readonly Kernel _kernel;
    private readonly ITextEmbeddingGenerationService _embeddings;
    private readonly IChatCompletionService _chat;
    private readonly InMemoryVectorStore _store = new();

    private const int MaxChunkChars = 800;

    public RagService(Kernel kernel)
    {
        _kernel     = kernel;
        _embeddings = kernel.GetRequiredService<ITextEmbeddingGenerationService>();
        _chat       = kernel.GetRequiredService<IChatCompletionService>();
    }

    /// <summary>Reads every .md/.txt file in a folder, chunks it, embeds it, and stores it.</summary>
    public async Task IngestFolderAsync(string folder)
    {
        if (!Directory.Exists(folder))
            throw new DirectoryNotFoundException($"Data folder not found: {folder}");

        string[] files = Directory
            .GetFiles(folder, "*.*", SearchOption.AllDirectories)
            .Where(f => f.EndsWith(".md", StringComparison.OrdinalIgnoreCase)
                     || f.EndsWith(".txt", StringComparison.OrdinalIgnoreCase))
            .ToArray();

        foreach (string file in files)
        {
            string content = await File.ReadAllTextAsync(file);
            await IngestTextAsync(content, Path.GetFileName(file));
        }

        Console.WriteLine($"Ingested {_store.Count} chunk(s) from {files.Length} file(s).");
    }

    /// <summary>Chunks, embeds, and stores a single document's text. Returns chunks added.</summary>
    public async Task<int> IngestTextAsync(string content, string source)
    {
        int added = 0;
        foreach (string chunk in Chunk(content, MaxChunkChars))
        {
            IList<ReadOnlyMemory<float>> result =
                await _embeddings.GenerateEmbeddingsAsync(new[] { chunk });
            _store.Add(chunk, source, result[0]);
            added++;
        }
        return added;
    }

    /// <summary>Number of chunks currently in the vector store.</summary>
    public int ChunkCount => _store.Count;

    /// <summary>Answers a question using the most relevant stored chunks as context.</summary>
    public async Task<string> AskAsync(string question, int topK = 4)
        => (await AskDetailedAsync(question, topK)).Answer;

    /// <summary>
    /// Same as <see cref="AskAsync"/> but also returns the source chunks that were
    /// retrieved, so callers (e.g. a Web API) can show citations and scores.
    /// </summary>
    public async Task<RagAnswer> AskDetailedAsync(string question, int topK = 4)
    {
        if (_store.Count == 0)
            return new RagAnswer("No documents have been ingested yet.", Array.Empty<SearchResult>());

        // Retrieve: embed the question and find the closest chunks.
        IList<ReadOnlyMemory<float>> qResult =
            await _embeddings.GenerateEmbeddingsAsync(new[] { question });
        IReadOnlyList<SearchResult> hits = _store.Search(qResult[0], topK);

        // Build a context block with numbered sources so the model can cite them.
        string context = string.Join(
            "\n\n---\n\n",
            hits.Select((h, i) => $"[Source {i + 1}: {h.Source}]\n{h.Text}"));

        const string systemPrompt =
            """
            You are a helpful assistant that answers questions strictly using the
            provided context. If the answer is not contained in the context, reply:
            "I don't have that information in the provided documents."
            Always cite the source number(s) you used, e.g. [Source 1].
            """;

        string userPrompt =
            $"""
            Context:
            {context}

            Question: {question}

            Answer (cite your sources):
            """;

        var history = new ChatHistory();
        history.AddSystemMessage(systemPrompt);
        history.AddUserMessage(userPrompt);

        ChatMessageContent response = await _chat.GetChatMessageContentAsync(history, kernel: _kernel);
        return new RagAnswer(response.Content ?? "(no response)", hits);
    }

    /// <summary>
    /// Splits text into ~MaxChunkChars chunks on paragraph boundaries.
    /// Good enough for a demo; a production system would use a smarter,
    /// token-aware splitter with overlap.
    /// </summary>
    private static IEnumerable<string> Chunk(string text, int maxChars)
    {
        string[] paragraphs = text.Split(
            new[] { "\n\n", "\r\n\r\n" },
            StringSplitOptions.RemoveEmptyEntries);

        var current = new StringBuilder();
        foreach (string paragraph in paragraphs)
        {
            string p = paragraph.Trim();
            if (current.Length + p.Length > maxChars && current.Length > 0)
            {
                yield return current.ToString().Trim();
                current.Clear();
            }
            current.AppendLine(p);
            current.AppendLine();
        }

        if (current.Length > 0)
            yield return current.ToString().Trim();
    }
}
