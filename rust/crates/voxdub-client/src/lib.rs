use std::net::TcpListener as StdTcpListener;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio::process::{Child, Command};
use url::Url;
use voxdub_core::{
    DiarizeAndBankRequest, ExtractBibleRequest, HealthResponse, Result, SeparateRequest,
    SeparateResponse, SeriesStyleGuide, SidecarApi, SidecarErrorPayload, SpeakerBank,
    SynthesizeRequest, SynthesizeResponse, TranscribeRequest, TranscribeResponse, TranslateRequest,
    TranslateResponse, VoxdubError,
};

pub fn validate_loopback_base_url(raw_url: &str) -> Result<String> {
    let parsed = Url::parse(raw_url).map_err(|e| {
        VoxdubError::InvalidInput(format!("invalid sidecar URL '{raw_url}': {e}"))
    })?;

    if parsed.scheme() != "http" {
        return Err(VoxdubError::InvalidInput(format!(
            "local-only guardrail: sidecar URL must use http:// scheme, got '{}'",
            parsed.scheme()
        )));
    }

    match parsed.host_str() {
        Some("127.0.0.1") | Some("localhost") => {}
        other => {
            return Err(VoxdubError::InvalidInput(format!(
                "local-only guardrail: sidecar URL must target 127.0.0.1 or localhost, got {:?}",
                other
            )));
        }
    }

    Ok(raw_url.trim_end_matches('/').to_string())
}

pub fn allocate_loopback_port() -> Result<u16> {
    let listener = StdTcpListener::bind("127.0.0.1:0").map_err(|e| {
        VoxdubError::InvalidInput(format!("failed to bind ephemeral loopback port: {e}"))
    })?;
    let port = listener
        .local_addr()
        .map_err(|e| VoxdubError::InvalidInput(format!("failed to read local port: {e}")))?
        .port();
    Ok(port)
}

#[derive(Debug, Clone)]
pub struct HttpSidecarClient {
    base_url: String,
    http: reqwest::Client,
}

pub const DEFAULT_SIDECAR_REQUEST_TIMEOUT: Duration = Duration::from_secs(14_400);

impl HttpSidecarClient {
    pub fn new(base_url: &str) -> Result<Self> {
        let timeout = std::env::var("VOXDUB_HTTP_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&s| s > 0)
            .map(Duration::from_secs)
            .unwrap_or(DEFAULT_SIDECAR_REQUEST_TIMEOUT);
        Self::with_timeout(base_url, timeout)
    }

    pub fn with_timeout(base_url: &str, timeout: Duration) -> Result<Self> {
        let normalized = validate_loopback_base_url(base_url)?;
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(timeout)
            .build()
            .map_err(|e| VoxdubError::Sidecar {
                code: "CLIENT_INIT_ERROR".to_string(),
                step: "init".to_string(),
                message: e.to_string(),
                retriable: false,
            })?;
        Ok(Self {
            base_url: normalized,
            http,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    async fn decode_response<T: DeserializeOwned>(
        resp: reqwest::Response,
        default_step: &str,
    ) -> Result<T> {
        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| VoxdubError::Sidecar {
            code: "HTTP_READ_ERROR".to_string(),
            step: default_step.to_string(),
            message: e.to_string(),
            retriable: true,
        })?;

        if status.is_success() {
            return serde_json::from_slice::<T>(&bytes).map_err(VoxdubError::Json);
        }

        if let Ok(err_payload) = serde_json::from_slice::<SidecarErrorPayload>(&bytes) {
            return Err(VoxdubError::Sidecar {
                code: err_payload.code,
                step: err_payload.step,
                message: err_payload.message,
                retriable: err_payload.retriable,
            });
        }

        Err(VoxdubError::Sidecar {
            code: format!("HTTP_{}", status.as_u16()),
            step: default_step.to_string(),
            message: String::from_utf8_lossy(&bytes).trim().to_string(),
            retriable: status.is_server_error(),
        })
    }

    async fn post_json<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        path: &str,
        step_name: &str,
        payload: &Req,
    ) -> Result<Resp> {
        let resp = self
            .http
            .post(self.endpoint(path))
            .json(payload)
            .send()
            .await
            .map_err(|e| VoxdubError::Sidecar {
                code: "HTTP_TRANSPORT_ERROR".to_string(),
                step: step_name.to_string(),
                message: e.to_string(),
                retriable: true,
            })?;
        Self::decode_response(resp, step_name).await
    }
}

#[async_trait]
impl SidecarApi for HttpSidecarClient {
    async fn health(&self) -> Result<HealthResponse> {
        let resp = self
            .http
            .get(self.endpoint("/health"))
            .send()
            .await
            .map_err(|e| VoxdubError::Sidecar {
                code: "HTTP_TRANSPORT_ERROR".to_string(),
                step: "health".to_string(),
                message: e.to_string(),
                retriable: true,
            })?;
        Self::decode_response(resp, "health").await
    }

    async fn separate(&self, req: &SeparateRequest) -> Result<SeparateResponse> {
        self.post_json("/separate", "separate", req).await
    }

    async fn diarize_and_bank(&self, req: &DiarizeAndBankRequest) -> Result<SpeakerBank> {
        self.post_json("/diarize-and-bank", "diarize_and_bank", req)
            .await
    }

    async fn transcribe(&self, req: &TranscribeRequest) -> Result<TranscribeResponse> {
        self.post_json("/transcribe", "transcribe", req).await
    }

    async fn extract_bible(&self, req: &ExtractBibleRequest) -> Result<SeriesStyleGuide> {
        self.post_json("/extract-bible", "extract_bible", req).await
    }

    async fn translate(&self, req: &TranslateRequest) -> Result<TranslateResponse> {
        self.post_json("/translate", "translate", req).await
    }

    async fn synthesize(&self, req: &SynthesizeRequest) -> Result<SynthesizeResponse> {
        self.post_json("/synthesize", "synthesize", req).await
    }
}

pub struct SidecarProcessManager {
    client: HttpSidecarClient,
    child: Option<Child>,
}

impl SidecarProcessManager {
    pub async fn spawn(sidecar_dir: &Path, startup_timeout: Duration) -> Result<Self> {
        if !sidecar_dir.exists() {
            return Err(VoxdubError::InvalidInput(format!(
                "sidecar directory does not exist: {}",
                sidecar_dir.display()
            )));
        }
        let port = allocate_loopback_port()?;
        let base_url = format!("http://127.0.0.1:{port}");
        let args = vec![
            "run".to_string(),
            "--inexact".to_string(),
            "--directory".to_string(),
            sidecar_dir.to_string_lossy().into_owned(),
            "uvicorn".to_string(),
            "voxdub_sidecar.app:app".to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--log-level".to_string(),
            "warning".to_string(),
        ];
        Self::spawn_command("uv", &args, &base_url, startup_timeout).await
    }

    pub async fn spawn_command(
        program: &str,
        args: &[String],
        base_url: &str,
        startup_timeout: Duration,
    ) -> Result<Self> {
        let client = HttpSidecarClient::new(base_url)?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| VoxdubError::Sidecar {
                code: "SIDECAR_SPAWN_ERROR".to_string(),
                step: "startup".to_string(),
                message: format!("failed to spawn '{program}': {e}"),
                retriable: false,
            })?;

        let deadline = Instant::now() + startup_timeout;
        let poll_client = HttpSidecarClient::with_timeout(base_url, Duration::from_secs(2))?;
        loop {
            if let Ok(health) = poll_client.health().await
                && health.status == "ok"
            {
                return Ok(Self {
                    client,
                    child: Some(child),
                });
            }

            if let Some(exit_status) = child.try_wait().map_err(|e| VoxdubError::Sidecar {
                code: "SIDECAR_WAIT_ERROR".to_string(),
                step: "startup".to_string(),
                message: e.to_string(),
                retriable: false,
            })? {
                return Err(VoxdubError::Sidecar {
                    code: "SIDECAR_EXITED_EARLY".to_string(),
                    step: "startup".to_string(),
                    message: format!("sidecar exited during startup with {exit_status}"),
                    retriable: false,
                });
            }

            if Instant::now() >= deadline {
                let _ = child.kill().await;
                return Err(VoxdubError::Sidecar {
                    code: "SIDECAR_STARTUP_TIMEOUT".to_string(),
                    step: "startup".to_string(),
                    message: format!(
                        "sidecar at {} did not pass /health within {:?}",
                        client.base_url(),
                        startup_timeout
                    ),
                    retriable: true,
                });
            }

            tokio::time::sleep(Duration::from_millis(150)).await;
        }
    }

    pub async fn attach(base_url: &str, health_timeout: Duration) -> Result<Self> {
        let client = HttpSidecarClient::new(base_url)?;
        let poll_client = HttpSidecarClient::with_timeout(base_url, Duration::from_secs(2))?;
        let deadline = Instant::now() + health_timeout;
        loop {
            match poll_client.health().await {
                Ok(_) => {
                    return Ok(Self {
                        client,
                        child: None,
                    });
                }
                Err(last_err) => {
                    if Instant::now() >= deadline {
                        return Err(last_err);
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    }

    pub fn client(&self) -> &HttpSidecarClient {
        &self.client
    }

    pub fn base_url(&self) -> &str {
        self.client.base_url()
    }

    pub async fn shutdown(&mut self) -> Result<()> {
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };

        #[cfg(unix)]
        if let Some(pid) = child.id() {
            let _ = std::process::Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status();
        }

        let grace = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
        if grace.is_err() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        Ok(())
    }
}

impl Drop for SidecarProcessManager {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            #[cfg(unix)]
            if let Some(pid) = child.id() {
                let _ = std::process::Command::new("kill")
                    .args(["-TERM", &pid.to_string()])
                    .status();
            }
            let _ = child.start_kill();
        }
    }
}
