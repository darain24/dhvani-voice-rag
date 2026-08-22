import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Dhvani — HH Goa 2026 Multilingual Voice RAG",
  description: "Grounded, cited answers across 10 Indian languages.",
};

export default function RootLayout({children}: Readonly<{children: React.ReactNode}>) {
  return <html lang="en"><body>{children}</body></html>;
}
