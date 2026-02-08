"use client";

import { useEffect, useState, useRef } from "react";
import { motion } from "framer-motion";

const TYPE_SPEED = 90;
const DELETE_SPEED = 60;
const PAUSE_AFTER_TYPE = 2000;
const PAUSE_AFTER_DELETE = 400;

export function TypewriterText({ className = "" }: { className?: string }) {
  const [displayed, setDisplayed] = useState("");
  const [phase, setPhase] = useState<"typing-here" | "pausing-here" | "deleting-here" | "pause-before-emergent" | "typing-emergent" | "done">("typing-here");
  const timeoutRef = useRef<ReturnType<typeof setTimeout>>(undefined);

  useEffect(() => {
    switch (phase) {
      case "typing-here":
        if (displayed.length < 5) {
          timeoutRef.current = setTimeout(() => {
            setDisplayed("here.".slice(0, displayed.length + 1));
          }, TYPE_SPEED);
        } else {
          timeoutRef.current = setTimeout(() => setPhase("pausing-here"), PAUSE_AFTER_TYPE);
        }
        break;
      case "pausing-here":
        setPhase("deleting-here");
        break;
      case "deleting-here":
        if (displayed.length > 0) {
          timeoutRef.current = setTimeout(() => {
            setDisplayed(displayed.slice(0, -1));
          }, DELETE_SPEED);
        } else {
          timeoutRef.current = setTimeout(() => setPhase("pause-before-emergent"), PAUSE_AFTER_DELETE);
        }
        break;
      case "pause-before-emergent":
        setPhase("typing-emergent");
        break;
      case "typing-emergent":
        if (displayed.length < 9) {
          timeoutRef.current = setTimeout(() => {
            setDisplayed("emergent.".slice(0, displayed.length + 1));
          }, TYPE_SPEED);
        } else {
          setPhase("done");
        }
        break;
      case "done":
        break;
    }

    return () => clearTimeout(timeoutRef.current);
  }, [displayed, phase]);

  return (
    <motion.span
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.3 }}
      className={className}
    >
      <span className="italic">{displayed}</span>
      {" "}
      <span
        className="inline-block w-[3px] h-[0.85em] bg-[var(--accent)] align-middle"
        style={{ animation: "blink 1s step-end infinite" }}
      />
    </motion.span>
  );
}
