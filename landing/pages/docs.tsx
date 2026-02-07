import Head from "next/head";
import { useState } from "react";

const sections = [
  {
    id: "quickstart",
    title: "Quick Start",
    content: `## Installation

\`\`\`bash
pip install emergentdb
\`\`\`

## Basic Usage

\`\`\`python
from emergentdb import EmergentDB

# Initialize the database
db = EmergentDB(dim=128)

# Insert vectors
db.insert(vectors, metadata)

# Query
results = db.query(query_vector, k=10)
\`\`\`

EmergentDB will automatically optimize its index structure using MAP-ELITES as you use it. No configuration needed.`,
  },
  {
    id: "api",
    title: "API Reference",
    content: `## EmergentDB Class

### Constructor

\`\`\`python
EmergentDB(dim: int, metric: str = "cosine")
\`\`\`

- **dim** — Dimensionality of your vectors
- **metric** — Distance metric: \`"cosine"\`, \`"euclidean"\`, or \`"dot"\`

### Methods

- \`insert(vectors, metadata=None)\` — Add vectors to the database
- \`query(vector, k=10)\` — Find k nearest neighbors
- \`delete(ids)\` — Remove vectors by ID
- \`evolve()\` — Manually trigger a MAP-ELITES optimization step`,
  },
  {
    id: "concepts",
    title: "Concepts",
    content: `## MAP-ELITES

MAP-ELITES is a quality-diversity algorithm that maintains a grid of solutions, where each cell represents a unique behavioral niche. EmergentDB uses this to explore diverse index configurations while optimizing for query performance.

## Self-Restructuring

Unlike traditional databases that rely on a fixed index structure (e.g., HNSW, IVF), EmergentDB continuously evolves its internal organization. Each "generation" tests new configurations and keeps the best performers across different query patterns.

## Behavioral Dimensions

The MAP-ELITES grid axes represent different behavioral characteristics of the index — such as memory usage vs. recall, or build time vs. query latency. This ensures the database discovers configurations that excel across multiple objectives.`,
  },
  {
    id: "github",
    title: "GitHub",
    content: `## Source Code

EmergentDB is open source. Contributions, issues, and stars are welcome.

**Repository:** [github.com/justrach/emergentDB](https://github.com/justrach/emergentDB)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Submit a pull request

See the repository README for detailed contribution guidelines.`,
  },
];

export default function Docs() {
  const [active, setActive] = useState("quickstart");
  const current = sections.find((s) => s.id === active)!;

  return (
    <>
      <Head>
        <title>Docs — EmergentDB</title>
      </Head>

      <div className="max-w-6xl mx-auto px-6 py-16 flex flex-col md:flex-row gap-12">
        {/* Sidebar */}
        <aside className="md:w-56 flex-shrink-0">
          <h2 className="font-display font-bold text-lg mb-6">Documentation</h2>
          <nav className="flex flex-row md:flex-col gap-2">
            {sections.map((s) => (
              <button
                key={s.id}
                onClick={() => setActive(s.id)}
                className={`text-left text-sm px-3 py-2 rounded-lg transition-colors ${
                  active === s.id
                    ? "bg-accent/10 text-accent"
                    : "text-foreground/50 hover:text-foreground hover:bg-white/5"
                }`}
              >
                {s.title}
              </button>
            ))}
          </nav>
        </aside>

        {/* Content */}
        <article className="flex-1 min-w-0">
          <div className="prose prose-invert prose-sm max-w-none">
            {current.content.split("\n").map((line, i) => {
              if (line.startsWith("## ")) {
                return (
                  <h2 key={i} className="font-display text-2xl font-bold mt-8 mb-4 first:mt-0">
                    {line.replace("## ", "")}
                  </h2>
                );
              }
              if (line.startsWith("### ")) {
                return (
                  <h3 key={i} className="font-display text-lg font-semibold mt-6 mb-3">
                    {line.replace("### ", "")}
                  </h3>
                );
              }
              if (line === "```bash" || line === "```python" || line === "```") {
                return null;
              }
              if (line.startsWith("- ")) {
                return (
                  <li key={i} className="text-foreground/60 ml-4 mb-1">
                    {renderInlineCode(line.replace("- ", ""))}
                  </li>
                );
              }
              if (line.trim() === "") return <div key={i} className="h-3" />;

              // Code lines (indented or after code block markers)
              const prevLine = i > 0 ? current.content.split("\n")[i - 1] : "";
              const isCode =
                (prevLine?.startsWith("```") && !line.startsWith("#") && !line.startsWith("-")) ||
                line.startsWith("pip ") ||
                line.startsWith("from ") ||
                line.startsWith("db.") ||
                line.startsWith("db =") ||
                line.startsWith("results") ||
                line.startsWith("EmergentDB(") ||
                line.startsWith("# ");

              if (isCode && !line.startsWith("## ")) {
                return (
                  <pre key={i} className="bg-white/5 rounded-lg px-4 py-1 font-mono text-sm text-accent/80 overflow-x-auto">
                    {line}
                  </pre>
                );
              }

              return (
                <p key={i} className="text-foreground/60 leading-relaxed mb-2">
                  {renderInlineCode(line)}
                </p>
              );
            })}
          </div>
        </article>
      </div>
    </>
  );
}

function renderInlineCode(text: string) {
  const parts = text.split(/(`[^`]+`)/);
  return parts.map((part, i) => {
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code key={i} className="bg-white/5 px-1.5 py-0.5 rounded text-accent/80 text-xs font-mono">
          {part.slice(1, -1)}
        </code>
      );
    }
    // Handle markdown links
    const linkMatch = part.match(/\[([^\]]+)\]\(([^)]+)\)/);
    if (linkMatch) {
      return (
        <a key={i} href={linkMatch[2]} target="_blank" rel="noopener noreferrer" className="text-accent hover:underline">
          {linkMatch[1]}
        </a>
      );
    }
    // Handle bold
    if (part.includes("**")) {
      const boldParts = part.split(/(\*\*[^*]+\*\*)/);
      return boldParts.map((bp, j) => {
        if (bp.startsWith("**") && bp.endsWith("**")) {
          return <strong key={j}>{bp.slice(2, -2)}</strong>;
        }
        return bp;
      });
    }
    return part;
  });
}
