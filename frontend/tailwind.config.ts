import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#FFFFFF",
        bento: "#F5F5F7",
        hairline: "#D2D2D7",
        ink: {
          primary: "#1D1D1F",
          secondary: "#6E6E73",
        },
        apple: {
          blue: "#0071E3",
          blueHover: "#0077ED",
        },
      },
      fontFamily: {
        sans: [
          "-apple-system",
          "BlinkMacSystemFont",
          '"SF Pro Display"',
          '"SF Pro Text"',
          '"Helvetica Neue"',
          "sans-serif",
        ],
      },
      letterSpacing: {
        display: "-0.03em",
      },
    },
  },
  plugins: [],
} satisfies Config;
