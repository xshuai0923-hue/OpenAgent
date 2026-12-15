import {createChat} from "./components/chat.js";
import {createDiagnostics} from "./components/diagnostics.js";
import {createKnowledge} from "./components/knowledge.js";
import {createLogin} from "./components/login.js";
import {createSettings} from "./components/settings.js";
import {createSidebar} from "./components/sidebar.js";

const loginView = document.querySelector("#login-view");
const chatView = document.querySelector("#chat-view");
const connectionStatus = document.querySelector("#connection-status");
const workspaceTitle = document.querySelector("#workspace-title");
const requestMessage = document.querySelector("#request-message");
const retrievalToggle = document.querySelector("#knowledge-toggle");
const retrievalIndicator = document.querySelector("#retrieval-indicator");
const sidebarToggle = document.querySelector("#sidebar-toggle");
const sidebarScrim = document.querySelector("#sidebar-scrim");
let toolsAvailable = false;

const diagnostics = createDiagnostics(document.querySelector("#diagnostics-content"));
createSettings(document.querySelector("#settings-content"));

const chat = createChat({
  form: document.querySelector("#agent-form"),
  input: document.querySelector("#agent-input"),
  submit: document.querySelector("#agent-submit"),
  messageList: document.querySelector("#message-list"),
  emptyState: document.querySelector("#empty-chat"),
});

const closeMobileSidebar = () => {
  document.body.classList.remove("sidebar-open");
  sidebarScrim.hidden = true;
};

const sidebar = createSidebar({
  list: document.querySelector("#draft-list"),
  newButton: document.querySelector("#new-chat"),
  onSelect: (draft) => {
    workspaceTitle.textContent = draft.title;
    chat.render(draft.messages);
    closeMobileSidebar();
  },
});

const updateRetrievalLabel = () => {
  retrievalIndicator.textContent = retrievalToggle.checked
    ? "知识库检索已开启"
    : "普通对话";
  retrievalIndicator.dataset.active = String(retrievalToggle.checked);
};

const knowledge = createKnowledge({
  form: document.querySelector("#knowledge-form"),
  fileInput: document.querySelector("#knowledge-file"),
  submit: document.querySelector("#knowledge-submit"),
  refreshButton: document.querySelector("#knowledge-refresh"),
  status: document.querySelector("#knowledge-status"),
  documents: document.querySelector("#knowledge-documents"),
  message: document.querySelector("#knowledge-message"),
  toggle: retrievalToggle,
  onAvailability: updateRetrievalLabel,
});
retrievalToggle.addEventListener("change", updateRetrievalLabel);

const refreshCapabilities = async () => {
  toolsAvailable = false;
  try {
    const response = await fetch("/capabilities", {credentials: "same-origin"});
    if (!response.ok) {
      diagnostics.update({tools: "Unavailable"});
      const code = await readErrorCode(response);
      if (response.status === 401 || code === "authentication_required") {
        showLogin();
        login.focus();
      }
      return false;
    }
    const body = await response.json();
    toolsAvailable =
      body?.tools?.enabled === true &&
      Array.isArray(body.tools.names) &&
      body.tools.names.includes("get_current_datetime");
    diagnostics.update({tools: toolsAvailable ? "Available" : "Unavailable"});
    return true;
  } catch {
    diagnostics.update({tools: "Unavailable"});
    return false;
  }
};

const showChat = (authentication) => {
  loginView.hidden = true;
  chatView.hidden = false;
  connectionStatus.textContent = "已就绪";
  connectionStatus.dataset.state = "ready";
  diagnostics.update({
    authentication,
    uiStatus: "已就绪",
  });
  const draft = sidebar.active() ?? sidebar.create();
  workspaceTitle.textContent = draft.title;
  chat.render(draft.messages);
  chat.setBusy(true);
  knowledge.refresh();
  void refreshCapabilities().then((ready) => {
    chat.setBusy(!ready);
    requestMessage.textContent = ready ? "" : "连接检查未完成，请刷新页面重试。";
  });
};

const showLogin = () => {
  loginView.hidden = false;
  chatView.hidden = true;
  connectionStatus.textContent = "待解锁";
  connectionStatus.dataset.state = "locked";
  diagnostics.update({
    authentication: "Required",
    uiStatus: "Authentication required",
  });
};

const login = createLogin({
  form: document.querySelector("#authentication-form"),
  credentialInput: document.querySelector("#authentication-credential"),
  submitButton: document.querySelector("#authentication-submit"),
  message: document.querySelector("#authentication-message"),
  onAuthenticated: () => showChat("Authenticated in this page"),
  onState: (state) => diagnostics.update(state),
});

const errorMessages = {
  authentication_failed: "访问凭据不正确，请重试。",
  authentication_required: "登录已失效，请重新解锁。",
  request_rejected: "请求未被接受，请检查后重试。",
  runtime_failure: "本次请求未能完成，请稍后重试。",
  retrieval_unavailable: "Knowledge retrieval is unavailable; the model was not called.",
  index_rebuild_required: "The knowledge index must be rebuilt for the current embedding profile.",
  index_rebuild_in_progress: "The knowledge index is rebuilding. Try again shortly.",
  tools_unavailable: "Tools are unavailable; the model was not called.",
  web_search_unavailable: "Web search is unavailable; the model was not called again.",
};

const readErrorCode = async (response) => {
  try {
    const body = await response.json();
    return typeof body?.error?.code === "string" ? body.error.code : null;
  } catch {
    return null;
  }
};

const boundedHistory = (messages) => {
  const pairs = [];
  let characters = 0;
  for (let index = messages.length - 2; index >= 0 && pairs.length < 20; index -= 2) {
    const user = messages[index];
    const assistant = messages[index + 1];
    if (user?.role !== "user" || assistant?.role !== "assistant") {
      break;
    }
    const pair = [
      {role: "user", content: user.content.slice(0, 20000)},
      {role: "assistant", content: assistant.content.slice(0, 20000)},
    ];
    const nextCharacters = pair[0].content.length + pair[1].content.length;
    if (characters + nextCharacters > 64000) {
      break;
    }
    pairs.unshift(...pair);
    characters += nextCharacters;
  }
  return pairs;
};

chat.onSubmit(async (input) => {
  const draft = sidebar.active();
  if (draft === null) {
    return;
  }

  const history = boundedHistory(draft.messages);
  const payload = {input, history};
  if (retrievalToggle.checked) {
    payload.retrieval = {enabled: true, top_k: 5};
  }
  if (toolsAvailable) {
    payload.tools = {enabled: true};
  }

  const startedAt = performance.now();
  chat.setBusy(true);
  chat.renderPending(draft.messages, input);
  const waitLabel = retrievalToggle.checked
    ? "Retrieving knowledge and waiting for the model"
    : "正在等待模型回复";
  const updateWaitMessage = () => {
    const elapsedSeconds = Math.floor((performance.now() - startedAt) / 1000);
    requestMessage.textContent = `${waitLabel} · ${elapsedSeconds}s`;
  };
  updateWaitMessage();
  const waitTimer = window.setInterval(updateWaitMessage, 1000);
  diagnostics.update({uiStatus: "Thinking...", lastRequest: "Pending"});

  try {
    const response = await fetch("/agent/run", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      credentials: "same-origin",
      body: JSON.stringify(payload),
    });

    const duration = `${Math.round(performance.now() - startedAt)} ms`;
    if (!response.ok) {
      const code = await readErrorCode(response);
      const knownMessage = errorMessages[code];
      const displayMessage = knownMessage ?? "请求失败，请稍后重试。";
      chat.renderFailure(draft.messages, input, displayMessage);
      requestMessage.textContent = "请求未完成";
      diagnostics.update({
        lastRequest: code ?? `HTTP ${response.status}`,
        lastDuration: duration,
        uiStatus: "Error",
      });
      if (code === "authentication_required") {
        showLogin();
        login.focus();
      }
      return;
    }

    const result = await response.json();
    if (typeof result.output !== "string") {
      chat.renderFailure(
        draft.messages,
        input,
        "服务返回的数据不完整，请重试。",
      );
      requestMessage.textContent = "请求未完成";
      diagnostics.update({
        lastRequest: "Invalid response",
        lastDuration: duration,
        uiStatus: "Error",
      });
      return;
    }

    draft.messages.push(
      {role: "user", content: input},
      {
        role: "assistant",
        content: result.output,
        retrieval: result.retrieval,
        webSearch: result.web_search,
      },
    );
    sidebar.updateTitle(draft, input);
    workspaceTitle.textContent = draft.title;
    chat.render(draft.messages);
    requestMessage.textContent = "";
    diagnostics.update({
      lastRequest: "Completed",
      lastDuration: duration,
      uiStatus: "已就绪",
    });
  } catch {
    chat.renderFailure(
      draft.messages,
      input,
      "暂时无法连接服务，请检查连接后重试。",
    );
    requestMessage.textContent = "请求未完成";
    diagnostics.update({
      lastRequest: "Network failure",
      lastDuration: `${Math.round(performance.now() - startedAt)} ms`,
      uiStatus: "Error",
    });
  } finally {
    window.clearInterval(waitTimer);
    chat.setBusy(false);
  }
});

document.querySelectorAll(".panel-trigger").forEach((trigger) => {
  trigger.addEventListener("click", () => {
    document.querySelectorAll(".side-panel").forEach((panel) => {
      panel.hidden = panel.id !== trigger.dataset.panel;
    });
    if (trigger.dataset.panel === "knowledge-panel") {
      knowledge.refresh();
    }
    closeMobileSidebar();
  });
});

document.querySelectorAll(".panel-close").forEach((button) => {
  button.addEventListener("click", () => {
    button.closest(".side-panel").hidden = true;
  });
});

sidebarToggle.addEventListener("click", () => {
  if (window.matchMedia("(max-width: 720px)").matches) {
    document.body.classList.add("sidebar-open");
    sidebarScrim.hidden = false;
    return;
  }
  document.body.classList.toggle("sidebar-collapsed");
  sidebarToggle.setAttribute(
    "aria-expanded",
    String(!document.body.classList.contains("sidebar-collapsed")),
  );
});
document.querySelector("#sidebar-close").addEventListener("click", closeMobileSidebar);
sidebarScrim.addEventListener("click", closeMobileSidebar);

updateRetrievalLabel();
showChat("Not established");
