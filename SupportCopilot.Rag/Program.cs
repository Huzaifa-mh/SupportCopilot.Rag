using System.Numerics.Tensors;
using System.Text.Json;
using Microsoft.Extensions.AI;
using OllamaSharp;

// ==========================================
// 1. CONNECT to the embedding model
// ==========================================
var httpClient = new HttpClient
{
    BaseAddress = new Uri("https://fun-trader-falling-duke.trycloudflare.com/"),
    Timeout = TimeSpan.FromMinutes(5)
};
IEmbeddingGenerator<string, Embedding<float>> embedder =
    new OllamaApiClient(httpClient, "nomic-embed-text");

// ==========================================
// 2. LOAD the policy and CHUNK it (one clause per chunk)
// ==========================================
string text = await File.ReadAllTextAsync(Path.Combine(AppContext.BaseDirectory, "policy.txt"));

List<string> chunks = text
    .Replace("\r\n", "\n")
    .Split("\n\n", StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
    .Where(c => char.IsDigit(c[0]))
    .ToList();

// ==========================================
// 3. EMBED every chunk once
// ==========================================
var embeddings = await embedder.GenerateAsync(chunks);

// ==========================================
// 4. SEARCH: embed the question, score every chunk, return the best topK
// ==========================================
async Task<List<(string Chunk, float Score)>> SearchAsync(string question, int topK = 3)
{
    var q = (await embedder.GenerateAsync([question]))[0].Vector;

    var scored = new List<(string Chunk, float Score)>();
    for (int i = 0; i < chunks.Count; i++)
    {
        float score = TensorPrimitives.CosineSimilarity(q.Span, embeddings[i].Vector.Span);
        scored.Add((chunks[i], score));
    }
    return scored.OrderByDescending(s => s.Score).Take(topK).ToList();
}

// ==========================================
// 5. RETRIEVAL EVAL: run every case from retrievalcases.json
// ==========================================
string casesJson = await File.ReadAllTextAsync(Path.Combine(AppContext.BaseDirectory, "retrievalcases.json"));
var jsonOptions = new JsonSerializerOptions(JsonSerializerDefaults.Web);
var cases = JsonSerializer.Deserialize<List<RetrievalCase>>(casesJson, jsonOptions)!;

int hit1 = 0, hit3 = 0, answerable = 0;
var answerableTop = new List<float>();
var unanswerableTop = new List<float>();

foreach (var c in cases)
{
    var results = await SearchAsync(c.Question, topK: 3);

    // A chunk starts like "3. Damaged items...", so the clause number
    // is the text before the first '.'
    List<int> gotClauses = results.Select(r => int.Parse(r.Chunk.Split('.')[0])).ToList();

    // Unanswerable question: just record how high the best score was.
    if (c.ExpectedClauses.Count == 0)
    {
        unanswerableTop.Add(results[0].Score);
        continue;
    }

    answerable++;
    answerableTop.Add(results[0].Score);

    bool top1Ok = c.ExpectedClauses.Contains(gotClauses[0]);              // best result is a correct clause
    bool top3Ok = gotClauses.Any(g => c.ExpectedClauses.Contains(g));     // a correct clause is in the top 3

    if (top1Ok) hit1++;
    if (top3Ok) hit3++;

    if (!top1Ok)
        Console.WriteLine($"MISS: \"{c.Question}\" expected [{string.Join(",", c.ExpectedClauses)}], got [{string.Join(",", gotClauses)}]");
}

Console.WriteLine($"\nTop-1 hit: {hit1}/{answerable}");
Console.WriteLine($"Top-3 hit: {hit3}/{answerable}");
Console.WriteLine($"Answerable top scores:   {answerableTop.Min():F3} to {answerableTop.Max():F3}");
Console.WriteLine($"Unanswerable top scores: {unanswerableTop.Min():F3} to {unanswerableTop.Max():F3}");

// ==========================================
// 6. TYPES (must stay at the very bottom)
// ==========================================
public record RetrievalCase(string Question, List<int> ExpectedClauses);