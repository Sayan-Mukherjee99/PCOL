import { useEffect, useRef, useState } from "react";
import { Check, Link2 } from "lucide-react";
import { buildShareUrl, syncUrlWithParams } from "../../lib/presets";
import type { PredictRequest } from "../../types/api";

interface CopyShareLinkButtonProps {
  params: PredictRequest;
  className?: string;
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall back to execCommand when Clipboard API is blocked
    }
  }

  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  textarea.select();

  let copied = false;
  try {
    copied = document.execCommand("copy");
  } finally {
    document.body.removeChild(textarea);
  }
  return copied;
}

export function CopyShareLinkButton({
  params,
  className = "",
}: CopyShareLinkButtonProps) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleCopy = async () => {
    syncUrlWithParams(params);
    const shareUrl = buildShareUrl(params);
    const ok = await copyTextToClipboard(shareUrl);
    if (!ok) return;

    setCopied(true);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      setCopied(false);
      timerRef.current = null;
    }, 2000);
  };

  return (
    <button
      type="button"
      onClick={() => void handleCopy()}
      aria-live="polite"
      className={`inline-flex items-center justify-center gap-2 rounded-full border px-4 text-[13px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0071E3]/40 focus-visible:ring-offset-2 ${
        copied
          ? "border-[#34C759]/35 bg-[#34C759]/10 text-[#1F7A35]"
          : "border-black/[0.08] bg-white text-[#1D1D1F] hover:bg-[#FFFFFF] hover:border-black/[0.15] shadow-sm"
      } ${className}`}
    >
      {copied ? (
        <>
          <Check className="h-3.5 w-3.5 shrink-0" />
          <span>Link Copied!</span>
        </>
      ) : (
        <>
          <Link2 className="h-3.5 w-3.5 shrink-0 text-[#0071E3]" />
          <span>Copy Share Link</span>
        </>
      )}
    </button>
  );
}
