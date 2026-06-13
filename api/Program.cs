using Microsoft.SemanticKernel;
using SemanticKernelRag.Services;

// ---------------------------------------------------------------------------
// Azure OpenAI + Semantic Kernel RAG — ASP.NET Core minimal Web API.
//
// Wraps the same RagService the console app uses behind REST endpoints:
//   POST /documents      ingest a document (raw text)
//   POST /ask            ask a question; returns a grounded answer + sources
//   GET  /health         liveness + how many chunks are indexed
// Swagger UI is served at the application root ("/").
// ---------------------------------------------------------------------------

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();

// Read Azure OpenAI config (appsettings.json or environment variables).
string endpoint        = Require(builder.Configuration, "AzureOpenAI:Endpoint",  "AZURE_OPENAI_ENDPOINT");
string apiKey          = Require(builder.Configuration, "AzureOpenAI:ApiKey",    "AZURE_OPENAI_API_KEY");
string chatDeployment  = builder.Configuration["AzureOpenAI:ChatDeployment"]      ?? "gpt-4o-mini";
string embedDeployment = builder.Configuration["AzureOpenAI:EmbeddingDeployment"] ?? "text-embedding-3-small";

// Register a single Kernel and a single RagService for the app's lifetime, so
// the in-memory vector store persists across requests.
builder.Services.AddSingleton(_ =>
{
    var kb = Kernel.CreateBuilder();
    kb.AddAzureOpenAIChatCompletion(chatDeployment, endpoint, apiKey);
    kb.AddAzureOpenAITextEmbeddingGeneration(embedDeployment, endpoint, apiKey);
    return kb.Build();
});
builder.Services.AddSingleton<RagService>();

var app = builder.Build();

app.UseSwagger();
app.UseSwaggerUI(o => o.RoutePrefix = string.Empty); // Swagger at "/"

// Ingest the bundled sample documents once at startup (best-effort).
using (var scope = app.Services.CreateScope())
{
    var rag = scope.ServiceProvider.GetRequiredService<RagService>();
    string dataDir = Path.Combine(AppContext.BaseDirectory, "data");
    if (Directory.Exists(dataDir))
        await rag.IngestFolderAsync(dataDir);
}

// --- Endpoints -------------------------------------------------------------

app.MapGet("/health", (RagService rag) =>
    Results.Ok(new { status = "ok", indexedChunks = rag.ChunkCount }))
   .WithName("Health")
   .WithSummary("Liveness check and number of indexed chunks.");

app.MapPost("/documents", async (IngestRequest req, RagService rag) =>
{
    if (string.IsNullOrWhiteSpace(req.Text))
        return Results.BadRequest(new { error = "'text' is required." });

    string source = string.IsNullOrWhiteSpace(req.Source) ? "api-upload" : req.Source!;
    int added = await rag.IngestTextAsync(req.Text, source);
    return Results.Ok(new { source, chunksAdded = added, totalChunks = rag.ChunkCount });
})
.WithName("IngestDocument")
.WithSummary("Ingest a document (raw text) into the vector store.");

app.MapPost("/ask", async (AskRequest req, RagService rag) =>
{
    if (string.IsNullOrWhiteSpace(req.Question))
        return Results.BadRequest(new { error = "'question' is required." });

    RagAnswer result = await rag.AskDetailedAsync(req.Question, req.TopK ?? 4);

    var sources = result.Sources
        .Select(s => new SourceDto(s.Source, Math.Round(s.Score, 4), Preview(s.Text)))
        .ToList();

    return Results.Ok(new AskResponse(result.Answer, sources));
})
.WithName("Ask")
.WithSummary("Ask a question; returns an answer grounded in the indexed documents.");

app.Run();

// First ~160 characters of a chunk, for a compact citation preview.
static string Preview(string text)
    => text.Length <= 160 ? text : text[..160] + "…";

static string Require(IConfiguration cfg, string key, string envName)
{
    string? value = cfg[key];
    if (string.IsNullOrWhiteSpace(value))
        throw new InvalidOperationException(
            $"Missing configuration '{key}'. Set it in appsettings.json, " +
            $"or export the environment variable '{envName}'.");
    return value;
}

// --- DTOs ------------------------------------------------------------------

internal sealed record IngestRequest(string Text, string? Source);
internal sealed record AskRequest(string Question, int? TopK);
internal sealed record SourceDto(string Source, double Score, string Preview);
internal sealed record AskResponse(string Answer, IReadOnlyList<SourceDto> Sources);
