const addDetail = (list, label, value) => {
  const row = document.createElement("div");
  row.className = "detail-row";
  const term = document.createElement("dt");
  term.textContent = label;
  const description = document.createElement("dd");
  description.textContent = value;
  row.append(term, description);
  list.append(row);
};

export const createSettings = (list) => {
  addDetail(list, "Product", "OpenAgent v0.1.0 RC1");
  addDetail(list, "Frontend entry", "/ui/");
  addDetail(list, "Agent endpoint", "/agent/run");
  addDetail(list, "Provider", "Unavailable to the frontend");
  addDetail(list, "Model", "Unavailable to the frontend");
};
