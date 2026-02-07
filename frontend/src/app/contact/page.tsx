"use client";

import { useState } from "react";

export default function ContactPage() {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [message, setMessage] = useState("");

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const subject = encodeURIComponent(`EmergentDB Inquiry from ${name}`);
    const body = encodeURIComponent(`Name: ${name}\nEmail: ${email}\n\n${message}`);
    window.location.href = `mailto:emergentdb@proton.me?subject=${subject}&body=${body}`;
  };

  return (
    <div className="bg-[#09090B]">
      <section className="py-20 px-6">
        <div className="max-w-2xl mx-auto">
          <div className="text-center mb-12">
            <span className="mono-label text-[var(--accent)]">Contact</span>
            <h1 className="text-4xl md:text-5xl font-bold mt-4 mb-4">Get in Touch</h1>
            <p className="text-zinc-400 text-lg">
              Questions about EmergentDB? Enterprise inquiry? We&apos;d love to hear from you.
            </p>
          </div>

          <form onSubmit={handleSubmit} className="space-y-6">
            <div>
              <label htmlFor="name" className="block text-sm font-medium text-zinc-300 mb-2">
                Name
              </label>
              <input
                id="name"
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full px-4 py-3 rounded-lg bg-[#141419] border border-[#27272a] text-white placeholder-zinc-600 focus:outline-none focus:border-[var(--accent)]/50 focus:ring-1 focus:ring-[var(--accent)]/20 transition-colors"
                placeholder="Your name"
              />
            </div>

            <div>
              <label htmlFor="email" className="block text-sm font-medium text-zinc-300 mb-2">
                Email
              </label>
              <input
                id="email"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full px-4 py-3 rounded-lg bg-[#141419] border border-[#27272a] text-white placeholder-zinc-600 focus:outline-none focus:border-[var(--accent)]/50 focus:ring-1 focus:ring-[var(--accent)]/20 transition-colors"
                placeholder="you@example.com"
              />
            </div>

            <div>
              <label htmlFor="message" className="block text-sm font-medium text-zinc-300 mb-2">
                Message
              </label>
              <textarea
                id="message"
                required
                rows={6}
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                className="w-full px-4 py-3 rounded-lg bg-[#141419] border border-[#27272a] text-white placeholder-zinc-600 focus:outline-none focus:border-[var(--accent)]/50 focus:ring-1 focus:ring-[var(--accent)]/20 transition-colors resize-none"
                placeholder="Tell us about your use case..."
              />
            </div>

            <button
              type="submit"
              className="w-full py-3 rounded-full bg-[var(--accent)] text-[#09090B] font-semibold text-sm transition-all duration-200 hover:shadow-[0_0_24px_rgba(204,255,0,0.25)] active:scale-95"
            >
              Send Message
            </button>

            <p className="text-xs text-zinc-500 text-center">
              This opens your email client with a pre-filled message. You can also reach us directly at{" "}
              <a href="mailto:emergentdb@proton.me" className="text-[var(--accent)] hover:underline">
                emergentdb@proton.me
              </a>
              .
            </p>
          </form>

          <div className="mt-16 pt-12 border-t border-[#27272a]">
            <div className="grid md:grid-cols-2 gap-8">
              <div>
                <h3 className="font-semibold mb-2">Open Source</h3>
                <p className="text-sm text-zinc-400 mb-3">
                  File issues, request features, or contribute on GitHub.
                </p>
                <a
                  href="https://github.com/justrach/emergentDB"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-sm text-[var(--accent)] hover:underline"
                >
                  github.com/justrach/emergentDB
                </a>
              </div>
              <div>
                <h3 className="font-semibold mb-2">Enterprise</h3>
                <p className="text-sm text-zinc-400">
                  Need dedicated support, custom SLAs, or on-premise deployment? Use the form above or email us directly.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
