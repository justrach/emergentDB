"use client";

import React from "react";

// VS Code Dark+ inspired colors
const COLORS = {
  keyword: "#569cd6",    // blue — let, mut, for, in, use, fn, pub, struct, if, else, const
  control: "#c586c0",    // purple — use, return, break, continue
  string: "#ce9178",     // orange
  comment: "#6a9955",    // green
  number: "#b5cea8",     // light green
  type: "#4ec9b0",       // teal — types, structs
  function: "#dcdcaa",   // yellow — function calls, macros
  variable: "#9cdcfe",   // light blue
  operator: "#d4d4d4",   // default
  default: "#d4d4d4",
  shellCmd: "#dcdcaa",   // yellow for commands
  shellFlag: "#9cdcfe",  // light blue for flags
  shellComment: "#6a9955",
  shellString: "#ce9178",
  shellEnvVar: "#9cdcfe",
  jsonKey: "#9cdcfe",
  jsonString: "#ce9178",
  jsonNumber: "#b5cea8",
};

function highlightRust(code: string): React.ReactNode[] {
  const lines = code.split("\n");
  return lines.map((line, lineIdx) => {
    const parts: React.ReactNode[] = [];
    let remaining = line;
    let key = 0;

    const push = (text: string, color: string) => {
      if (text) parts.push(<span key={key++} style={{ color }}>{text}</span>);
    };

    // Comments
    const commentIdx = remaining.indexOf("//");
    if (commentIdx !== -1) {
      const before = remaining.slice(0, commentIdx);
      const comment = remaining.slice(commentIdx);
      remaining = before;
      processRustTokens(remaining, parts, () => key++);
      key = parts.length;
      push(comment, COLORS.comment);
      if (lineIdx < lines.length - 1) parts.push("\n");
      return <React.Fragment key={lineIdx}>{parts}</React.Fragment>;
    }

    processRustTokens(remaining, parts, () => key++);
    if (lineIdx < lines.length - 1) parts.push("\n");
    return <React.Fragment key={lineIdx}>{parts}</React.Fragment>;
  });
}

function processRustTokens(line: string, parts: React.ReactNode[], nextKey: () => number) {
  // Regex-based tokenization
  const tokenRegex = /("(?:[^"\\]|\\.)*")|(\b(?:use|let|mut|for|in|fn|pub|struct|impl|mod|if|else|return|match|const|where|type|trait|enum|self|super|crate|as|ref|move|async|await|loop|while|break|continue|unsafe|extern|dyn|true|false)\b)|((?:println|format|vec|todo|unimplemented|panic|assert|assert_eq|dbg)!)|((?:::)?[A-Z][A-Za-z0-9_]*(?:::[A-Za-z0-9_]+)*)|(\b[a-z_][a-z0-9_]*(?=\s*\())|(\b\d+(?:\.\d+)?\b)|([{}()\[\];:,.<>?!&|=+\-*/^%@#~]+)|(\s+)|([a-zA-Z_][a-zA-Z0-9_]*)/g;

  let match;
  let lastIndex = 0;

  while ((match = tokenRegex.exec(line)) !== null) {
    // Gap between matches
    if (match.index > lastIndex) {
      const gap = line.slice(lastIndex, match.index);
      parts.push(<span key={nextKey()} style={{ color: COLORS.default }}>{gap}</span>);
    }

    const [full, str, keyword, macro_, type_, func, num, op, ws, ident] = match;

    if (str) {
      parts.push(<span key={nextKey()} style={{ color: COLORS.string }}>{full}</span>);
    } else if (keyword) {
      const controlKw = ["use", "return", "break", "continue", "for", "in", "if", "else", "match", "loop", "while"];
      const color = controlKw.includes(keyword) ? COLORS.control : COLORS.keyword;
      parts.push(<span key={nextKey()} style={{ color }}>{full}</span>);
    } else if (macro_) {
      parts.push(<span key={nextKey()} style={{ color: COLORS.function }}>{full}</span>);
    } else if (type_) {
      parts.push(<span key={nextKey()} style={{ color: COLORS.type }}>{full}</span>);
    } else if (func) {
      parts.push(<span key={nextKey()} style={{ color: COLORS.function }}>{full}</span>);
    } else if (num) {
      parts.push(<span key={nextKey()} style={{ color: COLORS.number }}>{full}</span>);
    } else if (op) {
      parts.push(<span key={nextKey()} style={{ color: COLORS.operator }}>{full}</span>);
    } else if (ws) {
      parts.push(full);
    } else if (ident) {
      parts.push(<span key={nextKey()} style={{ color: COLORS.variable }}>{full}</span>);
    } else {
      parts.push(<span key={nextKey()} style={{ color: COLORS.default }}>{full}</span>);
    }

    lastIndex = match.index + full.length;
  }

  if (lastIndex < line.length) {
    parts.push(<span key={nextKey()} style={{ color: COLORS.default }}>{line.slice(lastIndex)}</span>);
  }
}

function highlightShell(code: string): React.ReactNode[] {
  const lines = code.split("\n");
  return lines.map((line, lineIdx) => {
    const parts: React.ReactNode[] = [];
    let key = 0;

    const trimmed = line.trimStart();
    const indent = line.slice(0, line.length - trimmed.length);

    if (indent) parts.push(indent);

    if (trimmed.startsWith("#")) {
      parts.push(<span key={key++} style={{ color: COLORS.shellComment }}>{trimmed}</span>);
    } else {
      // Tokenize shell line
      const tokenRegex = /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(--?[a-zA-Z][\w-]*)|([A-Z_]+=)|(\b(?:curl|git|cd|cargo|python|python3|pip|source|mkdir|npm|bun)\b)|(\\$)|(\{[\s\S]*?\})|(\b\d+\b)|(\s+)|([^\s]+)/g;

      let match;
      while ((match = tokenRegex.exec(trimmed)) !== null) {
        const [full, str, flag, envVar, cmd, cont, braces, num, ws, other] = match;
        if (str) {
          parts.push(<span key={key++} style={{ color: COLORS.shellString }}>{full}</span>);
        } else if (flag) {
          parts.push(<span key={key++} style={{ color: COLORS.shellFlag }}>{full}</span>);
        } else if (envVar) {
          parts.push(<span key={key++} style={{ color: COLORS.shellEnvVar }}>{full}</span>);
        } else if (cmd) {
          parts.push(<span key={key++} style={{ color: COLORS.shellCmd }}>{full}</span>);
        } else if (cont) {
          parts.push(<span key={key++} style={{ color: COLORS.operator }}>{full}</span>);
        } else if (braces) {
          // Try to highlight JSON-like content
          parts.push(<span key={key++} style={{ color: COLORS.default }}>{full}</span>);
        } else if (num) {
          parts.push(<span key={key++} style={{ color: COLORS.number }}>{full}</span>);
        } else if (ws) {
          parts.push(full);
        } else {
          parts.push(<span key={key++} style={{ color: COLORS.default }}>{full}</span>);
        }
      }
    }

    if (lineIdx < lines.length - 1) parts.push("\n");
    return <React.Fragment key={lineIdx}>{parts}</React.Fragment>;
  });
}

interface CodeBlockProps {
  code: string;
  language: "rust" | "shell";
  filename: string;
  className?: string;
}

export function CodeBlock({ code, language, filename, className = "" }: CodeBlockProps) {
  const highlighted = language === "rust" ? highlightRust(code) : highlightShell(code);

  return (
    <div className={`bg-[var(--code-bg)] rounded-xl overflow-hidden border border-[var(--border)] ${className}`}>
      <div className="flex items-center px-4 py-3 bg-[var(--code-header)] border-b border-white/10">
        <span className="text-xs text-white/40 font-mono">{filename}</span>
      </div>
      <pre className="p-6 overflow-x-auto text-sm">
        <code className="font-mono">{highlighted}</code>
      </pre>
    </div>
  );
}
