import { createFileRoute } from "@tanstack/react-router";
import SonarApp from "@/components/sonar/SonarApp";

const TITLE = "SONAR — Neuromorphic Acoustic Intelligence";
const DESCRIPTION =
  "Real-time interface for a spiking-neural-network acoustic event detector and four-microphone sound localizer.";

// The whole screen is a WebGL instrument, so it renders in the browser only.
export const Route = createFileRoute("/")({
  ssr: false,
  head: () => ({
    meta: [
      { title: TITLE },
      { name: "description", content: DESCRIPTION },
      { property: "og:title", content: TITLE },
      { property: "og:description", content: DESCRIPTION },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: SonarApp,
});
