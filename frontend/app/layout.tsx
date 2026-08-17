import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Dhvani — Grounded answers across India",
  description: "Voice-enabled multilingual hybrid RAG",
};

export default function RootLayout({children}: Readonly<{children: React.ReactNode}>) {
  return <html lang="en"><body>{children}</body></html>;
}

