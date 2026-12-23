"use strict";

const get = id => document.getElementById(id);
const kinds = { goods: "Блага", chores: "Обязанности" };
function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

const menu = document.querySelector(".menu-toggle");
if (menu) {
  menu.hidden = false;
  function setMenu(open) {
    menu.setAttribute("aria-expanded", String(open));
    menu.textContent = open ? "Закрыть" : "Меню";
  }
  menu.addEventListener("click", () => setMenu(menu.getAttribute("aria-expanded") !== "true"));
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
      setMenu(false);
      menu.focus();
    }
  });
}

const algorithmDescriptions = {
  "Round-Robin": {
    goods: "Участники по очереди выбирают по одной вещи. Каждый берёт самую ценную для себя из оставшихся. Порядок участников в каждом раунде одинаковый.",
    chores: "Участники по очереди берут по одной работе. Каждый выбирает наименее затратную для себя из оставшихся. Порядок участников в каждом раунде одинаковый.",
  },
  MaxSW: {
    goods: "Сначала оценки участников приводят к одной шкале. Затем каждую вещь получает тот, кто оценил её выше остальных. Так суммарная полезность максимальна.",
  },
  MinSW: {
    chores: "Сначала оценки участников приводят к одной шкале. Затем каждую работу получает тот, для кого она наименее затратна. Так общие затраты минимальны.",
  },
  "MNW (exact)": {
    goods: "Алгоритм ищет делёж с наибольшим произведением полезностей участников. Для малых задач перебираем все дележи, для больших используем целочисленное программирование.",
  },
  "EF1-opt (exact)": {
    goods: "Среди дележей, удовлетворяющих EF1, алгоритм ищет наибольшую суммарную полезность.",
    chores: "Среди распределений, удовлетворяющих EF1, алгоритм ищет наименьшие суммарные затраты.",
  },
};

function algorithmButton(method, kind, { icon = false } = {}) {
  const aliases = {
    "Точный ориентир": "EF1-opt (exact)",
    "Эвристика": kind === "goods" ? "Round-Robin" : "MinSW",
  };
  const name = Object.hasOwn(aliases, method) ? aliases[method] : method;
  const description = Object.hasOwn(algorithmDescriptions, name) && algorithmDescriptions[name][kind];
  if (!description) return null;
  const button = element("button", icon ? "?" : method, icon ? "series-info" : "algorithm-name");
  button.type = "button";
  button.setAttribute("aria-haspopup", "dialog");
  if (icon) button.setAttribute("aria-label", "Об алгоритме " + method);
  button.addEventListener("click", () => {
    get("algorithm-info-title").textContent = name;
    get("algorithm-info-kind").textContent = kinds[kind];
    get("algorithm-info-text").textContent = description;
    get("algorithm-dialog").showModal();
  });
  return button;
}

// Keep bookmarks from the former two-page dashboard working.
const page = document.body.dataset.page;
function redirectBookmark() {
  const hash = location.hash;
  const query = new URLSearchParams(location.search);
  if (page === "index") {
    if (hash.startsWith("#method")) return location.replace("project.html" + hash);
    if (hash.startsWith("#scaling")) return location.replace("scaling.html" + location.search + hash);
    if (query.has("run")) return location.replace("run.html" + location.search);
    if (/^#(example|worked-|intro-title)/.test(hash)) return location.replace("examples.html" + hash);
  }
  if ((page === "examples" || page === "index") && /^#(paper|inputs)/.test(hash)) {
    location.replace("data.html" + hash);
  }
}
redirectBookmark();
window.addEventListener("hashchange", redirectBookmark);
