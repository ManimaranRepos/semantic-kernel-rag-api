using Microsoft.Extensions.Configuration;
using Microsoft.SemanticKernel;
using SemanticKernelRag.Services;

// ---------------------------------------------------------------------------
// Azure OpenAI + Semantic Kernel RAG  (console demo)
//
// Pipeline:  documents -> chunk -> embed -> in-memory vector store
//            question  -> embed -> cosine search -> top-K chunks
//            top-K chunks + question -> Azure OpenAI chat -> grounded answer
// ---------------------------------------------------------------------------

Console.OutputEncoding = System.Text.Encoding.UTF8;

// 1. Configuration. Endpoint/key come from appsettings.json OR environment
//    variables. Never commit a real key — prefer the env vars below.
var config = new ConfigurationBuilder()
    .SetBasePath(AppContext.BaseDirectory)
    .AddJsonFile("appsettings.json", optional: true)
    .AddEnvironmentVariables()
    .Build();

string endpoint        = Require(config, "AzureOpenAI:Endpoint",  "AZURE_OPENAI_ENDPOINT");
string apiKey          = Require(config, "AzureOpenAI:ApiKey",    "AZURE_OPENAI_API_KEY");
string chatDeployment  = config["AzureOpenAI:ChatDeployment"]      ?? "gpt-4o-mini";
string embedDeployment = config["AzureOpenAI:EmbeddingDeployment"] ?? "text-embedding-3-small";

// 2. Build the kernel with an Azure OpenAI chat model and an embedding model.
//    These two AddAzureOpenAI* calls are the whole "wiring" — everything else
//    is plain C#.
var builder = Kernel.CreateBuilder();
builder.AddAzureOpenAIChatCompletion(chatDeployment, endpoint, apiKey);
builder.AddAzureOpenAITextEmbeddingGeneration(embedDeployment, endpoint, apiKey);
Kernel kernel = builder.Build();

// 3. Ingest the sample documents into the vector store.
var rag = new RagService(kernel);

string dataDir = Path.Combine(AppContext.BaseDirectory, "data");
if (!Directory.Exists(dataDir)) dataDir = "data";
await rag.IngestFolderAsync(dataDir);

Console.WriteLine();
Console.WriteLine("RAG ready. Ask a question about the sample company docs (type 'exit' to quit).");
Console.WriteLine("Try: \"How many vacation days do employees get?\"");
Console.WriteLine("     \"Does the RoboVac X1 work on carpet?\"");
Console.WriteLine();

// 4. Interactive question/answer loop.
while (true)
{
    Console.Write("You: ");
    string? question = Console.ReadLine();
    if (string.IsNullOrWhiteSpace(question)) continue;
    if (question.Trim().Equals("exit", StringComparison.OrdinalIgnoreCase) ||
        question.Trim().Equals("quit", StringComparison.OrdinalIgnoreCase)) break;

    Console.WriteLine();
    string answer = await rag.AskAsync(question);
    Console.WriteLine($"Assistant: {answer}");
    Console.WriteLine();
}

// Reads a required setting from config; throws a clear error if it is missing.
static string Require(IConfiguration cfg, string key, string envName)
{
    string? value = cfg[key];
    if (string.IsNullOrWhiteSpace(value))
    {
        throw new InvalidOperationException(
            $"Missing configuration '{key}'. Set it in appsettings.json, " +
            $"or export the environment variable '{envName}'.");
    }
    return value;
}
