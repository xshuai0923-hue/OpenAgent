export const createSidebar = ({list, newButton, onSelect}) => {
  const drafts = [];
  let activeId = null;

  const active = () => drafts.find((draft) => draft.id === activeId) ?? null;

  const render = () => {
    list.replaceChildren();
    drafts.forEach((draft) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "draft-button";
      button.textContent = draft.title;
      button.setAttribute("aria-current", String(draft.id === activeId));
      button.addEventListener("click", () => {
        activeId = draft.id;
        render();
        onSelect(draft);
      });
      list.append(button);
    });
  };

  const create = () => {
    const draft = {
      id: crypto.randomUUID(),
      title: `新对话 ${drafts.length + 1}`,
      messages: [],
    };
    drafts.unshift(draft);
    activeId = draft.id;
    render();
    onSelect(draft);
    return draft;
  };

  const updateTitle = (draft, input) => {
    if (draft.messages.length === 2) {
      const summary = input.replace(/\s+/g, " ").trim();
      draft.title = summary.length > 32 ? `${summary.slice(0, 32)}...` : summary;
      render();
    }
  };

  newButton.addEventListener("click", create);

  return {active, create, updateTitle};
};
