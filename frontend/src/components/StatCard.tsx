"use client";

import { ReactNode } from "react";

interface StatCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon?: ReactNode;
  highlight?: boolean;
}

export function StatCard({
  title,
  value,
  subtitle,
  icon,
  highlight = false,
}: StatCardProps) {
  return (
    <div className={`stat-card ${highlight ? 'border-white/20' : ''}`}>
      <div className="flex items-start justify-between mb-3">
        <span className="mono-label">{title}</span>
        {icon && <div className="text-zinc-500">{icon}</div>}
      </div>
      <div className="flex items-baseline gap-2">
        <span className="text-3xl font-bold text-white">
          {value}
        </span>
      </div>
      {subtitle && (
        <p className="text-sm text-zinc-500 mt-2">{subtitle}</p>
      )}
    </div>
  );
}
