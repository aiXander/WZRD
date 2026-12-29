//! JSON-RPC over WebSocket — the IPC surface the Tauri shell talks to
//! (§3.11). Synchronous tungstenite + thread-per-connection because the
//! expected fan-out is ~1 (the Tauri sidecar process) plus occasional MCP
//! consumers in Phase 7. No async runtime required.
//!
//! Each accepted connection runs in its own thread that:
//!   - reads JSON-RPC requests off the wire,
//!   - synchronously dispatches via `rpc::dispatch` (which queues commands
//!     and blocks on a reply channel for state mutations),
//!   - and pulls telemetry frames off its bus subscription, forwarding them
//!     as JSON-RPC notifications.
//!
//! The render thread never touches a socket and never blocks on a client.

use std::collections::HashSet;
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use crossbeam_channel::Sender;
use serde_json::{json, Value};
use tungstenite::{accept, Message};

use crate::rpc::{self, EngineCommand, JsonRpcRequest, RpcContext, RpcError};
use crate::telemetry::TelemetryFrame;

/// Stops the listen + accept loop when dropped, and closes every open
/// connection: the port is free when drop returns (≤ one 50 ms accept tick)
/// and clients see a disconnect instead of talking to a dead engine — so an
/// embedding host can tear one engine down and boot another in-process.
pub struct ServerHandle {
    shutdown: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// Bind on `addr`, spawn the accept loop on its own thread, return a handle
/// whose drop signals shutdown. A bind failure is returned; the engine core
/// propagates it, so a busy port fails the engine's boot.
pub fn serve(
    addr: SocketAddr,
    cmd_tx: Sender<EngineCommand>,
    ctx: RpcContext,
) -> Result<ServerHandle> {
    let listener =
        TcpListener::bind(addr).with_context(|| format!("binding WS socket on {addr}"))?;
    listener
        .set_nonblocking(true)
        .context("setting WS listener nonblocking")?;
    let bound = listener.local_addr().unwrap_or(addr);
    log::info!("WS JSON-RPC listening on ws://{bound}");

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_c = Arc::clone(&shutdown);
    let join = thread::Builder::new()
        .name("ws-accept".into())
        .spawn(move || accept_loop(listener, cmd_tx, ctx, shutdown_c))
        .context("spawning WS accept thread")?;

    Ok(ServerHandle {
        shutdown,
        join: Some(join),
    })
}

fn accept_loop(
    listener: TcpListener,
    cmd_tx: Sender<EngineCommand>,
    ctx: RpcContext,
    shutdown: Arc<AtomicBool>,
) {
    loop {
        if shutdown.load(Ordering::Relaxed) {
            break;
        }
        match listener.accept() {
            Ok((stream, peer)) => {
                log::info!("WS connection from {peer}");
                let cmd_tx = cmd_tx.clone();
                let ctx = ctx.clone();
                let shutdown = Arc::clone(&shutdown);
                thread::Builder::new()
                    .name(format!("ws-conn-{peer}"))
                    .spawn(move || match handshake(stream) {
                        Ok(ws) => conn_loop(ws, cmd_tx, ctx, shutdown),
                        Err(e) => log::warn!("WS handshake failed: {e:#}"),
                    })
                    .ok();
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                log::warn!("WS accept: {e}");
                thread::sleep(Duration::from_millis(200));
            }
        }
    }
    log::info!("WS accept loop exiting");
}

/// The WebSocket handshake, on the connection's own thread and with a limit: a socket that
/// connects and says nothing (a port probe, a browser's speculative connection) used to
/// hold the accept loop, and every later client with it, for as long as it stayed open.
fn handshake(stream: TcpStream) -> Result<tungstenite::WebSocket<TcpStream>> {
    stream.set_nonblocking(false).context("setting the accepted stream blocking")?;
    stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT))?;
    accept(stream).map_err(|e| anyhow!("{e}"))
}

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(3);

/// Queue `msg` and push what the socket takes now. The socket is non-blocking, so a
/// message bigger than the kernel's send buffer (the effect catalog is) comes back
/// `WouldBlock` with the rest still queued inside tungstenite: that is not a failure,
/// [`conn_loop`]'s flush drains it over its next ticks. Treating it as one dropped the
/// connection on every large reply.
fn send_queued(
    ws: &mut tungstenite::WebSocket<std::net::TcpStream>,
    msg: Message,
) -> Result<(), tungstenite::Error> {
    match ws.send(msg) {
        Err(tungstenite::Error::Io(e)) if e.kind() == ErrorKind::WouldBlock => Ok(()),
        other => other,
    }
}

fn conn_loop(
    mut ws: tungstenite::WebSocket<std::net::TcpStream>,
    cmd_tx: Sender<EngineCommand>,
    ctx: RpcContext,
    shutdown: Arc<AtomicBool>,
) {
    // Subscription identity for this connection — starts unsubscribed.
    let mut subscription: Option<(u64, crossbeam_channel::Receiver<TelemetryFrame>)> = None;
    // §5.10 per-connection actor identity: WS connections default to
    // `agent` (a remote operator UI re-declares via `hello {actor: "ui"}`).
    let mut actor = rpc::Actor::Agent;
    let mut cpu = crate::perf::ThreadCpu::register(
        thread::current().name().unwrap_or("ws-conn").to_string(),
    );

    if let Err(e) = ws.get_mut().set_nonblocking(true) {
        log::warn!("WS: nonblocking toggle failed: {e}");
    }

    loop {
        cpu.tick();
        if shutdown.load(Ordering::Relaxed) {
            let _ = ws.close(None);
            let _ = ws.flush();
            break;
        }
        // Drain inbound requests.
        match ws.read() {
            Ok(Message::Text(text)) => {
                let response = handle_text(&text, &ctx, &cmd_tx, &mut subscription, &mut actor);
                if let Some(resp) = response {
                    if let Err(e) = send_queued(&mut ws, Message::Text(resp)) {
                        // A lost reply leaves its caller waiting out a timeout: say so.
                        log::warn!("WS reply send failed, closing the connection: {e}");
                        break;
                    }
                }
            }
            Ok(Message::Binary(_)) => {
                // Binary frames are not part of the protocol; drop silently.
            }
            Ok(Message::Ping(p)) => {
                let _ = send_queued(&mut ws, Message::Pong(p));
            }
            Ok(Message::Pong(_)) => {}
            Ok(Message::Close(_)) | Ok(Message::Frame(_)) => {
                let _ = ws.close(None);
                break;
            }
            Err(tungstenite::Error::Io(e)) if e.kind() == ErrorKind::WouldBlock => {}
            Err(tungstenite::Error::ConnectionClosed)
            | Err(tungstenite::Error::AlreadyClosed) => {
                break;
            }
            Err(e) => {
                log::trace!("WS read error (closing): {e}");
                break;
            }
        }

        // Drain outbound telemetry.
        if let Some((_, rx)) = subscription.as_ref() {
            while let Ok(frame) = rx.try_recv() {
                let notif = json!({
                    "jsonrpc": "2.0",
                    "method": "telemetry.event",
                    "params": {
                        "channel": frame.channel,
                        "payload": frame.payload,
                    },
                });
                let text = notif.to_string();
                crate::perf::count_telemetry(crate::perf::Hop::Ws, &frame.channel, text.len());
                if let Err(e) = send_queued(&mut ws, Message::Text(text)) {
                    // Telemetry is best effort and this loop runs at ~125 Hz: no warn spam.
                    log::debug!("WS notify send failed: {e}");
                    break;
                }
            }
        }

        // Flush + idle gently; while a large message is still draining, come back sooner.
        let draining = matches!(
            ws.flush(),
            Err(tungstenite::Error::Io(ref e)) if e.kind() == ErrorKind::WouldBlock
        );
        thread::sleep(Duration::from_millis(if draining { 1 } else { 8 }));
    }

    if let Some((id, _)) = subscription.take() {
        ctx.bus.unsubscribe(id);
    }
}

fn handle_text(
    raw: &str,
    ctx: &RpcContext,
    cmd_tx: &Sender<EngineCommand>,
    subscription: &mut Option<(u64, crossbeam_channel::Receiver<TelemetryFrame>)>,
    actor: &mut rpc::Actor,
) -> Option<String> {
    let req: JsonRpcRequest = match serde_json::from_str(raw) {
        Ok(r) => r,
        Err(e) => {
            return Some(
                json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") },
                })
                .to_string(),
            );
        }
    };
    let id = req.id.clone().unwrap_or(Value::Null);
    // Subscriptions are routed in-thread; they touch the per-connection
    // receiver, so they don't go through `rpc::dispatch`.
    if req.method == "telemetry.subscribe" {
        let channels = extract_channels(&req.params);
        if let Some((sub_id, _)) = subscription.take() {
            ctx.bus.unsubscribe(sub_id);
        }
        let (sub_id, rx) = ctx.bus.subscribe(channels.clone());
        *subscription = Some((sub_id, rx));
        return Some(
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "ok": true, "subscription_id": sub_id, "channels": channels },
            })
            .to_string(),
        );
    }
    if req.method == "telemetry.unsubscribe" {
        if let Some((sub_id, _)) = subscription.take() {
            ctx.bus.unsubscribe(sub_id);
        }
        return Some(
            json!({ "jsonrpc": "2.0", "id": id, "result": { "ok": true } }).to_string(),
        );
    }

    let result = rpc::dispatch(ctx, cmd_tx, &req, actor);
    let envelope = match result {
        Ok(value) => json!({ "jsonrpc": "2.0", "id": id, "result": value }),
        Err(err) => RpcError::to_json(&err, &id),
    };
    Some(envelope.to_string())
}

fn extract_channels(params: &Value) -> HashSet<String> {
    let arr = params.get("channels").and_then(Value::as_array);
    match arr {
        Some(arr) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        None => HashSet::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reply far bigger than the kernel's socket buffer must reach the client whole.
    /// The connection socket is non-blocking, so `send` reports `WouldBlock` with the
    /// rest queued; taking that for a failure dropped the connection on every large
    /// reply (`effect.describe` of the whole library).
    #[test]
    fn a_reply_larger_than_the_socket_buffer_arrives_whole() {
        const LEN: usize = 8 * 1024 * 1024;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = accept(stream).unwrap();
            ws.get_mut().set_nonblocking(true).unwrap();
            send_queued(&mut ws, Message::Text("x".repeat(LEN))).expect("a full socket is not a failure");
            // what conn_loop's tick does: flush until the socket has taken it all
            for _ in 0..20_000 {
                match ws.flush() {
                    Ok(()) => break,
                    Err(tungstenite::Error::Io(e)) if e.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                    }
                    Err(e) => panic!("flush failed: {e}"),
                }
            }
        });
        let (mut client, _) = tungstenite::connect(format!("ws://{addr}")).unwrap();
        let got = client.read().unwrap();
        assert_eq!(got.into_text().unwrap().len(), LEN);
        server.join().unwrap();
    }
}
