import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Neuro Scan | Brain MRI Research",
  description: "An educational brain MRI image classification project.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
