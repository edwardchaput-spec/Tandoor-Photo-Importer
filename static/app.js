"use strict";

const photoInput = document.querySelector("#photo");
const preview = document.querySelector("#preview");
if (photoInput && preview) {
  photoInput.addEventListener("change", () => {
    const file = photoInput.files[0];
    if (!file) return;
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    document.querySelector("#photo-label").textContent = file.name || "Photo ready";
  });
}

const scanForm = document.querySelector("#scan-form");
if (scanForm) {
  scanForm.addEventListener("submit", () => {
    document.querySelector("#scan-button").hidden = true;
    document.querySelector("#processing").hidden = false;
  });
}

function renumber(container) {
  container.querySelectorAll(".item-number").forEach((node, index) => {
    node.textContent = index + 1;
  });
}

document.addEventListener("click", (event) => {
  const remove = event.target.closest(".remove-item");
  if (remove) {
    const list = remove.closest(".repeat-list");
    remove.closest(".repeat-item").remove();
    renumber(list);
  }
  const add = event.target.closest(".add-item");
  if (add) {
    const target = document.querySelector("#" + add.dataset.target);
    const kind = add.dataset.target === "steps" ? "step" : "ingredient";
    const template = document.querySelector("#" + kind + "-template");
    target.appendChild(template.content.cloneNode(true));
    renumber(target);
  }
});
