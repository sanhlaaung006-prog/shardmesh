// ShardMesh shared protocol types (TypeScript mirror of rust/crates/protocol).
// Used by the WebView UI and the relay worker.

export type Role = "host" | "volunteer";

export interface Caps {
  mem_mb: number;
  abi: string;
  throughput_hint: number;
}

export interface ShardAssignment {
  device_token: string;
  shard_id: number;
  layer_start: number;
  layer_end: number; // exclusive
}

/** Wire messages (payload of relay frames; postcard bytes in Rust land). */
export type Message =
  | { t: "hello"; device_token: string; role: Role; caps: Caps }
  | { t: "hello_ack"; session_id: string; shard_map: ShardAssignment[] }
  | { t: "weight_chunk"; model_sha: string; index: number; total: number }
  | { t: "infer_req"; sample_id: number; shard_id: number; rows: number; cols: number }
  | { t: "infer_resp"; sample_id: number; shard_id: number; rows: number; cols: number }
  | { t: "stats"; device_token: string; busy: boolean; done_samples: number }
  | { t: "error"; message: string }
  | { t: "bye" };

/** Relay envelope used over the WebSocket (worker/relay.ts). */
export type RelayEnvelope =
  | { type: "relay"; to: string; payload: string /* base64 ciphertext */ }
  | { type: "relay"; from: string; payload: string }
  | { type: "presence"; peers: Array<{ token: string; busy: boolean }> }
  | { type: "busy"; busy: boolean }
  | { type: "error"; message: string };

/** Online Mode guardrail — enforced natively on Android too (ConnectivityManager). */
export function assertWifiOnly(isWifi: boolean, mode: "offline" | "online"): void {
  if (mode === "online" && !isWifi) {
    throw new Error("Online Mode is Wi-Fi only: current network is not Wi-Fi.");
  }
}
