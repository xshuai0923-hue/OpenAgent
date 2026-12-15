const messages = {
  authentication_failed: "访问凭据不正确，请重试。",
  request_rejected: "解锁请求未被接受，请重试。",
};

const readErrorCode = async (response) => {
  try {
    const body = await response.json();
    return typeof body?.error?.code === "string" ? body.error.code : null;
  } catch {
    return null;
  }
};

export const createLogin = ({
  form,
  credentialInput,
  submitButton,
  message,
  onAuthenticated,
  onState,
}) => {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (credentialInput.value === "") {
      message.textContent = "请输入访问凭据。";
      return;
    }

    let credential = credentialInput.value;
    credentialInput.disabled = true;
    submitButton.disabled = true;
    message.textContent = "正在验证访问凭据…";
    onState({uiStatus: "Authenticating", lastRequest: "Authentication pending"});

    try {
      const response = await fetch("/auth/session", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        credentials: "same-origin",
        body: JSON.stringify({credential}),
      });

      if (response.status === 204) {
        message.textContent = "";
        onState({lastRequest: "Authentication completed"});
        onAuthenticated();
        return;
      }

      const code = await readErrorCode(response);
      message.textContent = messages[code] ?? "暂时无法连接验证服务，请稍后重试。";
      onState({
        lastRequest: code ?? `HTTP ${response.status}`,
        uiStatus: "Authentication error",
      });
    } catch {
      message.textContent = "暂时无法连接验证服务，请稍后重试。";
      onState({lastRequest: "Network failure", uiStatus: "Authentication error"});
    } finally {
      credential = "";
      credentialInput.value = "";
      credentialInput.disabled = false;
      submitButton.disabled = false;
    }
  });

  return {
    focus: () => credentialInput.focus(),
  };
};
