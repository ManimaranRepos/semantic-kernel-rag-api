namespace SemanticKernelRag.Services;

/// <summary>
/// A minimal in-memory vector store. It keeps each text chunk alongside its
/// embedding and ranks chunks against a query embedding using cosine similarity.
///
/// This is deliberately simple so the retrieval step is fully visible. In
/// production you would swap this class for a real vector database
/// (pgvector, Qdrant, Pinecone, Azure AI Search) — see the README "Next steps".
/// </summary>
public sealed class InMemoryVectorStore
{
    private readonly List<Record> _records = new();

    public int Count => _records.Count;

    public void Add(string text, string source, ReadOnlyMemory<float> embedding)
        => _records.Add(new Record(text, source, embedding));

    /// <summary>Returns the top-K most similar chunks to the query embedding.</summary>
    public IReadOnlyList<SearchResult> Search(ReadOnlyMemory<float> query, int topK)
        => _records
            .Select(r => new SearchResult(r.Text, r.Source, CosineSimilarity(query.Span, r.Embedding.Span)))
            .OrderByDescending(r => r.Score)
            .Take(topK)
            .ToList();

    private static double CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot   += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        return dot / (Math.Sqrt(normA) * Math.Sqrt(normB) + 1e-10);
    }

    private readonly record struct Record(string Text, string Source, ReadOnlyMemory<float> Embedding);
}

/// <summary>One retrieved chunk plus its similarity score.</summary>
public readonly record struct SearchResult(string Text, string Source, double Score);

/// <summary>An answer plus the source chunks that grounded it.</summary>
public sealed record RagAnswer(string Answer, IReadOnlyList<SearchResult> Sources);
