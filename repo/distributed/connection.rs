use crate::distributed::message::Message;
use anyhow::{Result, bail};
use std::net::SocketAddr;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};

#[cfg(feature = "distributed")]
use socket2::{Socket, TcpKeepalive};
use std::time::Duration;

/// Maximum frame size to prevent OOM attacks (1GB)
const MAX_FRAME_SIZE: u32 = 1024 * 1024 * 1024;

/// TCP Keepalive default configuration (for smoke test regression protection)
/// Default: idle=600s, interval=60s, count=3 (Linux/Unix only; Windows doesn't support count)
#[cfg(feature = "distributed")]
pub const KEEPALIVE_IDLE_SECS: u64 = 600;
#[cfg(feature = "distributed")]
pub const KEEPALIVE_INTERVAL_SECS: u64 = 60;
#[cfg(feature = "distributed")]
pub const KEEPALIVE_COUNT: u32 = 3;

/// Represents a connection to a Worker
pub struct WorkerConnection {
    pub worker_id: u64,
    pub stream: TcpStream,
    pub address: SocketAddr,
}

impl WorkerConnection {
    /// Create new Worker connection
    pub fn new(worker_id: u64, stream: TcpStream, address: SocketAddr) -> Self {
        Self {
            worker_id,
            stream,
            address,
        }
    }

    /// Send message to Worker
    pub async fn send(&mut self, message: &Message) -> Result<()> {
        let bytes = message.to_bytes()?;
        let len = bytes.len() as u32;
        
        // Send message length first (4 bytes)
        self.stream.write_u32(len).await?;
        // Then send message content
        self.stream.write_all(&bytes).await?;
        self.stream.flush().await?;
        
        Ok(())
    }

    /// Receive message from Worker
    pub async fn recv(&mut self) -> Result<Message> {
        use tokio::io::ErrorKind;
        
        // Read message length first (4 bytes)
        let len = match self.stream.read_u32().await {
            Ok(len) => len as usize,
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                return Err(anyhow::anyhow!("Connection closed"));
            }
            Err(e) => return Err(e.into()),
        };
        
        // Read message content
        let mut buffer = vec![0u8; len];
        match self.stream.read_exact(&mut buffer).await {
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                return Err(anyhow::anyhow!("Connection closed while reading message"));
            }
            Err(e) => return Err(e.into()),
        }
        
        // Deserialize message
        Message::from_bytes(&buffer)
    }
}

/// Represents a connection to Master
pub struct MasterConnection {
    pub stream: TcpStream,
    pub master_address: SocketAddr,
}

impl MasterConnection {
    /// Create new Master connection
    pub fn new(stream: TcpStream, master_address: SocketAddr) -> Self {
        Self {
            stream,
            master_address,
        }
    }

    /// Connect to Master
    pub async fn connect(master_address: SocketAddr) -> Result<Self> {
        let stream = TcpStream::connect(master_address).await?;
        Ok(Self {
            stream,
            master_address,
        })
    }

    /// Send message to Master
    pub async fn send(&mut self, message: &Message) -> Result<()> {
        let bytes = message.to_bytes()?;
        let len = bytes.len() as u32;
        
        // Send message length first (4 bytes)
        self.stream.write_u32(len).await?;
        // Then send message content
        self.stream.write_all(&bytes).await?;
        self.stream.flush().await?;
        
        Ok(())
    }

    /// Receive message from Master
    pub async fn recv(&mut self) -> Result<Message> {
        use tokio::io::ErrorKind;
        
        // Read message length first (4 bytes)
        let len = match self.stream.read_u32().await {
            Ok(len) => len as usize,
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                return Err(anyhow::anyhow!("Connection closed unexpectedly"));
            }
            Err(e) => return Err(e.into()),
        };
        
        // Read message content
        let mut buffer = vec![0u8; len];
        match self.stream.read_exact(&mut buffer).await {
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                return Err(anyhow::anyhow!("Connection closed while reading message"));
            }
            Err(e) => return Err(e.into()),
        }
        
        // Deserialize message
        Message::from_bytes(&buffer)
    }
}

/// Set TCP keepalive on a TcpStream
/// 
/// Default settings (long-proof friendly, total timeout > 10 minutes):
/// - idle time: 10 minutes (600s) - time before first keepalive probe
/// - interval: 1 minute (60s) - time between keepalive probes
/// - count: 3 probes - number of probes before considering connection dead (Linux/Unix only)
/// 
/// Worst case detection window: idle + interval * count = 600 + 60 * 3 = 780s (13 minutes) > 10 minutes
/// 
/// This function safely transfers ownership: from_raw_* → set_keepalive → into_raw_* (no mem::forget)
#[cfg(feature = "distributed")]
pub fn set_tcp_keepalive(stream: &TcpStream) -> Result<()> {
    use tracing::debug;
    
    #[cfg(windows)]
    {
        use std::os::windows::io::{AsRawSocket, FromRawSocket, IntoRawSocket};
        
        // Get raw socket handle from tokio stream (borrow, doesn't take ownership)
        let raw_socket = stream.as_raw_socket();
        
        // Create socket2::Socket from raw handle (takes ownership temporarily)
        let socket = unsafe { Socket::from_raw_socket(raw_socket) };
        
        // Configure keepalive using public constants (Windows doesn't support count)
        let keepalive = TcpKeepalive::new()
            .with_time(Duration::from_secs(crate::distributed::connection::KEEPALIVE_IDLE_SECS))
            .with_interval(Duration::from_secs(crate::distributed::connection::KEEPALIVE_INTERVAL_SECS));
        // Note: Windows doesn't support with_retries, uses system defaults
        
        // Set keepalive (may fail on some platforms, but we handle it gracefully)
        match socket.set_tcp_keepalive(&keepalive) {
            Ok(_) => {
                debug!("[KEEPALIVE] Windows: Set keepalive (idle=600s, interval=60s, retries=system_default)");
            }
            Err(e) => {
                debug!("[KEEPALIVE] Windows: Failed to set keepalive (platform may not support): {}", e);
                // Continue - keepalive is optional for connection stability
            }
        }
        
        // Return ownership back to raw socket handle (no mem::forget needed)
        let _raw_socket_returned = socket.into_raw_socket();
        // The raw socket handle is now back in our control, tokio stream still owns it
    }
    
    #[cfg(not(windows))]
    {
        use std::os::unix::io::{AsRawFd, FromRawFd, IntoRawFd};
        
        // Get raw file descriptor from tokio stream (borrow, doesn't take ownership)
        let raw_fd = stream.as_raw_fd();
        
        // Create socket2::Socket from raw fd (takes ownership temporarily)
        let socket = unsafe { Socket::from_raw_fd(raw_fd) };
        
        // Configure keepalive using public constants (for smoke test regression protection)
        let keepalive = TcpKeepalive::new()
            .with_time(Duration::from_secs(crate::distributed::connection::KEEPALIVE_IDLE_SECS))
            .with_interval(Duration::from_secs(crate::distributed::connection::KEEPALIVE_INTERVAL_SECS))
            .with_retries(crate::distributed::connection::KEEPALIVE_COUNT);
        
        // Set keepalive (may fail on some platforms, but we handle it gracefully)
        match socket.set_tcp_keepalive(&keepalive) {
            Ok(_) => {
                debug!("[KEEPALIVE] Unix: Set keepalive (idle=600s, interval=60s, retries=3)");
            }
            Err(e) => {
                debug!("[KEEPALIVE] Unix: Failed to set keepalive (platform may not support): {}", e);
                // Continue - keepalive is optional for connection stability
            }
        }
        
        // Return ownership back to raw fd (no mem::forget needed)
        let _raw_fd_returned = socket.into_raw_fd();
        // The raw fd is now back in our control, tokio stream still owns it
    }
    
    Ok(())
}

#[cfg(not(feature = "distributed"))]
pub fn set_tcp_keepalive(_stream: &TcpStream) -> Result<()> {
    // No-op when distributed feature is not enabled
    Ok(())
}

/// Create TCP listener
pub async fn create_listener(address: SocketAddr) -> Result<TcpListener> {
    let listener = TcpListener::bind(address).await?;
    Ok(listener)
}

// ============ Generic Framed Send/Recv Functions ============

/// Send a frame: write u32 length + bytes + flush
/// Returns: (frame_len_bytes) - the payload bytes length (for metrics)
pub async fn send_frame<W: AsyncWriteExt + Unpin>(writer: &mut W, bytes: &[u8]) -> Result<usize> {
    let len = bytes.len() as u32;
    let frame_len_bytes = bytes.len();
    
    // Check frame size
    if len > MAX_FRAME_SIZE {
        bail!("Frame size {} exceeds maximum {}", len, MAX_FRAME_SIZE);
    }
    
    // Send message length first (4 bytes)
    writer.write_u32(len).await?;
    // Then send message content
    writer.write_all(bytes).await?;
    writer.flush().await?;
    
    Ok(frame_len_bytes)
}

/// Receive a frame: read u32 length, check limit, then read_exact
/// Returns: (bytes, frame_len_bytes) - the payload bytes and its length (for metrics)
pub async fn recv_frame<R: AsyncReadExt + Unpin>(reader: &mut R) -> Result<(Vec<u8>, usize)> {
    use tokio::io::ErrorKind;
    
    // Read message length first (4 bytes)
    let len = match reader.read_u32().await {
        Ok(len) => len,
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
            bail!("Connection closed");
        }
        Err(e) => return Err(e.into()),
    };
    
    // Check frame size to prevent OOM
    if len > MAX_FRAME_SIZE {
        bail!("Frame size {} exceeds maximum {}", len, MAX_FRAME_SIZE);
    }
    
    let frame_len_bytes = len as usize;
    
    // Read message content
    let mut buffer = vec![0u8; frame_len_bytes];
    match reader.read_exact(&mut buffer).await {
        Ok(_) => Ok((buffer, frame_len_bytes)),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
            bail!("Connection closed while reading message");
        }
        Err(e) => Err(e.into()),
    }
}

// ============ Transport Structure ============

/// Transport wraps split read/write halves with Message serialization
pub struct Transport {
    pub read_half: OwnedReadHalf,
    pub write_half: OwnedWriteHalf,
}

impl Transport {
    /// Create Transport from TcpStream
    pub fn new(stream: TcpStream) -> Self {
        let (read_half, write_half) = stream.into_split();
        Self {
            read_half,
            write_half,
        }
    }
    
    /// Split into separate read/write halves
    pub fn split(self) -> (OwnedReadHalf, OwnedWriteHalf) {
        (self.read_half, self.write_half)
    }
    
    /// Send a Message through the write half
    /// Returns: (frame_len_bytes, ser_ms) - payload bytes length and serialization time (ms)
    pub async fn send_message(write_half: &mut OwnedWriteHalf, message: &Message) -> Result<(usize, f64)> {
        use std::time::Instant;
        
        // Measure serialization time
        let ser_start = Instant::now();
        let bytes = message.to_bytes()?;
        let ser_ms = ser_start.elapsed().as_secs_f64() * 1000.0;
        
        // Send frame and get frame_len_bytes
        let frame_len_bytes = send_frame(write_half, &bytes).await?;
        
        Ok((frame_len_bytes, ser_ms))
    }
    
    /// Receive a Message from the read half
    /// Returns: (Message, frame_len_bytes) - the message and its payload bytes length (for metrics)
    pub async fn recv_message(read_half: &mut OwnedReadHalf) -> Result<(Message, usize)> {
        let (bytes, frame_len_bytes) = recv_frame(read_half).await?;
        let message = Message::from_bytes(&bytes)?;
        Ok((message, frame_len_bytes))
    }
}
