import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactCompiler: true,
  webpack: (config) => {
    // Ignore @mediapipe/pose - it's optional and we use WASM backend instead
    config.resolve.alias = {
      ...config.resolve.alias,
      '@mediapipe/pose': false,
    };
    return config;
  },
};

export default nextConfig;
