const fields = {
  authentication: "Locked",
  lastRequest: "None",
  lastDuration: "Not available",
  uiStatus: "Authentication required",
};

const labels = {
  authentication: "Authentication",
  lastRequest: "Last request",
  lastDuration: "Last request duration",
  uiStatus: "UI status",
};

export const createDiagnostics = (list) => {
  const render = () => {
    list.replaceChildren();
    Object.entries(fields).forEach(([name, value]) => {
      const row = document.createElement("div");
      row.className = "detail-row";
      const term = document.createElement("dt");
      term.textContent = labels[name];
      const description = document.createElement("dd");
      description.textContent = value;
      row.append(term, description);
      list.append(row);
    });
  };

  render();
  return {
    update: (values) => {
      Object.assign(fields, values);
      render();
    },
  };
};
