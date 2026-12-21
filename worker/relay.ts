// ShardMesh relay worker — rendezvous + message relay for Online Mode.
//
// Deploy on Cloudflare Workers (free tier, $0). Every phone dials OUT with a
// WebSocket (`wss://<host>/?token=<device-token>`), so no NAT traversal is
// ever needed. Frames are end-to-end encrypted by the clients — this worker
// only routes opaque payloads by device token and tracks presence.
//
// Limits (honest note): in-memory presence map = one isolate; fine at
// research scale. Durable Objects would be the upgrade path.

interface Conn {
  token: string;
  ws: WebSocket;
  busy: boolean;
}

const conns = new Map<string, Conn>();

export default {
  async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);
    const token = url.searchParams.get("token");
    const upgrade = req.headers.get("Upgrade");
    if (!token || upgrade?.toLowerCase() !== "websocket") {
      return new Response("ShardMesh relay — connect via WebSocket with ?token=", {
        status: 200,
        headers: { "content-type": "text/plain" },
      });
    }

    const pair = new WebSocketPair();
    const [client, server] = [pair[0], pair[1]];
    server.accept();

    const conn: Conn = { token, ws: server, busy: false };
    conns.set(token, conn);
    broadcast({ type: "presence", peers: peers() });

    server.addEventListener("message", (ev: MessageEvent) => {
      let msg: any;
      try {
        msg = JSON.parse(String(ev.data));
      } catch {
        return;
      }
      if (msg.type === "relay" && typeof msg.to === "string") {
        const target = conns.get(msg.to);
        if (target) {
          target.ws.send(
            JSON.stringify({ type: "relay", from: token, payload: msg.payload }),
          );
        } else {
          server.send(JSON.stringify({ type: "error", message: "peer offline: " + msg.to }));
        }
      } else if (msg.type === "busy") {
        conn.busy = !!msg.busy;
        broadcast({ type: "presence", peers: peers() });
      }
    });

    server.addEventListener("close", () => {
      conns.delete(token);
      broadcast({ type: "presence", peers: peers() });
    });

    return new Response(null, { status: 101, webSocket: client });
  },
};

function peers(): Array<{ token: string; busy: boolean }> {
  return [...conns.values()].map((c) => ({ token: c.token, busy: c.busy }));
}

function broadcast(obj: unknown): void {
  const s = JSON.stringify(obj);
  for (const c of conns.values()) {
    try {
      c.ws.send(s);
    } catch {
      /* closing */
    }
  }
}
