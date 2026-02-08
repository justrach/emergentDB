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
    <div className="bg-[var(--background)]">
      <section className="py-20 px-6">
        <div className="max-w-2xl mx-auto">
          <div className="text-center mb-12">
            <span className="mono-label text-[var(--foreground-muted)]">Contact</span>
            <h1 className="text-4xl md:text-5xl font-bold mt-4 mb-4">Get in Touch</h1>
            <p className="text-[var(--foreground-muted)] text-lg">
              Questions about EmergentDB? Enterprise inquiry? We&apos;d love to hear from you.
            </p>
          </div>

          <form onSubmit={handleSubmit} className="space-y-6">
            <div>
              <label htmlFor="name" className="block text-sm font-medium text-[var(--foreground)] mb-2">
                Name
              </label>
              <input
                id="name"
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full px-4 py-3 rounded-lg bg-[var(--background-secondary)] border border-[var(--border)] text-[var(--foreground)] placeholder-[var(--foreground-subtle)] focus:outline-none focus:border-[var(--accent)]/40 focus:ring-1 focus:ring-[var(--accent)]/20 transition-colors"
                placeholder="Your name"
              />
            </div>

            <div>
              <label htmlFor="email" className="block text-sm font-medium text-[var(--foreground)] mb-2">
                Email
              </label>
              <input
                id="email"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full px-4 py-3 rounded-lg bg-[var(--background-secondary)] border border-[var(--border)] text-[var(--foreground)] placeholder-[var(--foreground-subtle)] focus:outline-none focus:border-[var(--accent)]/40 focus:ring-1 focus:ring-[var(--accent)]/20 transition-colors"
                placeholder="you@example.com"
              />
            </div>

            <div>
              <label htmlFor="message" className="block text-sm font-medium text-[var(--foreground)] mb-2">
                Message
              </label>
              <textarea
                id="message"
                required
                rows={6}
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                className="w-full px-4 py-3 rounded-lg bg-[var(--background-secondary)] border border-[var(--border)] text-[var(--foreground)] placeholder-[var(--foreground-subtle)] focus:outline-none focus:border-[var(--accent)]/40 focus:ring-1 focus:ring-[var(--accent)]/20 transition-colors resize-none"
                placeholder="Tell us about your use case..."
              />
            </div>

            <button
              type="submit"
              className="w-full py-3 rounded-lg bg-[var(--accent)] text-[var(--accent-foreground)] font-semibold text-sm transition-all duration-200 hover:bg-[var(--accent-muted)] active:scale-95"
            >
              Send Message
            </button>

            <p className="text-xs text-[var(--foreground-subtle)] text-center">
              This opens your email client with a pre-filled message. You can also reach us directly at{" "}
              <a href="mailto:emergentdb@proton.me" className="text-[var(--foreground)] hover:underline">
                emergentdb@proton.me
              </a>
              .
            </p>
          </form>

          <div className="mt-16 pt-12 border-t border-[var(--border)]">
            <div className="grid md:grid-cols-2 gap-8">
              <div>
                <h3 className="font-semibold mb-2">Open Source</h3>
                <p className="text-sm text-[var(--foreground-muted)] mb-3">
                  File issues, request features, or contribute on GitHub.
                </p>
                <a
                  href="https://github.com/justrach/emergentDB"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-sm text-[var(--foreground)] hover:underline"
                >
                  github.com/justrach/emergentDB
                </a>
              </div>
              <div>
                <h3 className="font-semibold mb-2">Enterprise</h3>
                <p className="text-sm text-[var(--foreground-muted)]">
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
