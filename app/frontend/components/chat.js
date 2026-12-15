const appendInlineCode = (container, text) => {
  const fragments = text.split("`");
  fragments.forEach((fragment, index) => {
    const node =
      index % 2 === 1
        ? document.createElement("code")
        : document.createTextNode(fragment);
    if (index % 2 === 1) {
      node.textContent = fragment;
    }
    container.append(node);
  });
};

const createCodeBlock = (language, code) => {
  const wrapper = document.createElement("section");
  wrapper.className = "code-block";

  const heading = document.createElement("div");
  heading.className = "code-heading";
  const label = document.createElement("span");
  label.textContent = language || "code";
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "copy-button";
  copy.textContent = "复制";
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code);
      copy.textContent = "已复制";
    } catch {
      copy.textContent = "暂时无法复制";
    }
  });
  heading.append(label, copy);

  const pre = document.createElement("pre");
  const codeNode = document.createElement("code");
  codeNode.textContent = code;
  pre.append(codeNode);
  wrapper.append(heading, pre);
  return wrapper;
};

const appendMarkdown = (container, text) => {
  const sections = text.split("```");
  sections.forEach((section, index) => {
    if (index % 2 === 1) {
      const newline = section.indexOf("\n");
      const language = newline === -1 ? "" : section.slice(0, newline).trim();
      const code = newline === -1 ? section : section.slice(newline + 1);
      container.append(createCodeBlock(language, code));
      return;
    }

    section.split(/\n{2,}/).forEach((paragraphText) => {
      if (paragraphText === "") {
        return;
      }
      const paragraph = document.createElement("p");
      appendInlineCode(paragraph, paragraphText);
      container.append(paragraph);
    });
  });
};

const appendWebSearchEvidence = (article, webSearch) => {
  const evidence = document.createElement("div");
  evidence.className = "web-search-evidence";
  const label = document.createElement("span");
  label.textContent =
    webSearch.outcome === "matches"
      ? "网页参考来源"
      : "已搜索，未找到相关网页";
  evidence.append(label);
  if (Array.isArray(webSearch.sources)) {
    webSearch.sources.forEach((source) => {
      try {
        const parsed = new URL(source.url);
        if (
          !(parsed.protocol === "http:" || parsed.protocol === "https:") ||
          parsed.username !== "" ||
          parsed.password !== ""
        ) {
          return;
        }
        const link = document.createElement("a");
        link.className = "source-link";
        link.href = parsed.href;
        link.rel = "noopener noreferrer";
        link.target = "_blank";
        link.textContent = parsed.hostname;
        link.title =
          typeof source.title === "string" ? source.title : parsed.hostname;
        evidence.append(link);
      } catch {
        // Ignore malformed evidence rather than creating an unsafe link.
      }
    });
  }
  article.append(evidence);
};

const createMessage = ({role, content, retrieval, webSearch}) => {
  const article = document.createElement("article");
  article.className = `message message-${role}`;
  article.setAttribute("aria-label", role === "user" ? "You" : "OpenAgent");
  appendMarkdown(article, content);
  if (role === "assistant" && retrieval?.performed === true) {
    const evidence = document.createElement("div");
    evidence.className = "retrieval-evidence";
    const label = document.createElement("span");
    label.textContent =
      retrieval.outcome === "matches"
        ? "知识库依据"
        : "已检索，未找到相关资料";
    evidence.append(label);
    retrieval.citations.forEach((item) => {
      const citation = document.createElement("span");
      citation.className = "citation";
      citation.textContent = `${item.source_name} · chunk ${item.chunk_index + 1}`;
      evidence.append(citation);
    });
    article.append(evidence);
  }
  if (role === "assistant" && webSearch?.performed === true) {
    appendWebSearchEvidence(article, webSearch);
  }
  return article;
};

const createPendingMessage = () => {
  const article = document.createElement("article");
  article.className = "message message-assistant message-pending";
  article.setAttribute("aria-label", "OpenAgent");
  article.setAttribute("role", "status");

  const indicator = document.createElement("span");
  indicator.className = "thinking-indicator";
  indicator.setAttribute("aria-hidden", "true");
  for (let index = 0; index < 3; index += 1) {
    indicator.append(document.createElement("span"));
  }

  const label = document.createElement("span");
  label.className = "thinking-label";
  label.textContent = "正在整理回复";
  article.append(indicator, label);
  return article;
};

const createFailureMessage = (message) => {
  const article = document.createElement("article");
  article.className = "message message-assistant message-failure";
  article.setAttribute("aria-label", "OpenAgent request failed");
  const paragraph = document.createElement("p");
  paragraph.textContent = message;
  article.append(paragraph);
  return article;
};

export const createChat = ({form, input, submit, messageList, emptyState}) => {
  let handler = null;

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (input.value === "" || handler === null) {
      return;
    }
    const value = input.value;
    input.value = "";
    input.style.height = "auto";
    handler(value);
  });

  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  document.querySelectorAll(".suggestion").forEach((button) => {
    button.addEventListener("click", () => {
      input.value = button.dataset.prompt;
      input.dispatchEvent(new Event("input"));
      input.focus();
    });
  });

  const replaceMessages = (nodes, busy) => {
    messageList.replaceChildren(...nodes);
    messageList.setAttribute("aria-busy", String(busy));
    emptyState.hidden = nodes.length !== 0;
    messageList.hidden = nodes.length === 0;
    messageList.scrollTop = messageList.scrollHeight;
  };

  const render = (messages) => {
    replaceMessages(messages.map(createMessage), false);
  };

  return {
    focus: () => input.focus(),
    onSubmit: (nextHandler) => {
      handler = nextHandler;
    },
    render,
    renderPending: (messages, input) => {
      messageList.setAttribute("aria-busy", "true");
      replaceMessages(
        [
          ...messages.map(createMessage),
          createMessage({role: "user", content: input}),
          createPendingMessage(),
        ],
        true,
      );
    },
    renderFailure: (messages, input, message) => {
      messageList.setAttribute("aria-busy", "false");
      replaceMessages(
        [
          ...messages.map(createMessage),
          createMessage({role: "user", content: input}),
          createFailureMessage(message),
        ],
        false,
      );
    },
    setBusy: (busy) => {
      input.disabled = busy;
      submit.disabled = busy;
      submit.textContent = busy ? "···" : "↑";
      submit.setAttribute("aria-label", busy ? "正在生成回复" : "发送消息");
      if (!busy) {
        input.focus();
      }
    },
  };
};
