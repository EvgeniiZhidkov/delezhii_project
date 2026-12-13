"use strict";

const get = id => document.getElementById(id);
const kinds = { goods: "Блага", chores: "Обязанности" };
function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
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
    goods: "Алгоритм перебирает все варианты дележа благ и выбирает тот, у которого произведение полезностей участников наибольшее.",
  },
  "EF1-opt (exact)": {
    goods: "Для каждого дележа алгоритм находит пару, у которой после удаления самой ценной вещи из чужого набора остаётся больше всего зависти. Он выбирает делёж, где эта зависть минимальна. При равенстве выбирает вариант с большей суммарной полезностью.",
    chores: "Для каждого распределения алгоритм находит пару, у которой после удаления самой затратной работы из своего набора остаётся больше всего зависти. Он выбирает вариант, где эта зависть минимальна. При равенстве выбирает вариант с меньшими общими затратами.",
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

// Keep section links in sync with scrolling and direct links on either page.
const sectionLinks = [...document.querySelectorAll('.nav-links a[href^="#"]')];
const sections = sectionLinks.map(link => get(link.hash.slice(1)));
function markSection() {
  const top = document.querySelector(".site-header").offsetHeight + 48;
  const end = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const index = end ? sections.length - 1
    : Math.max(0, sections.findLastIndex(section => section.getBoundingClientRect().top <= top));
  if (sectionLinks[index].getAttribute("aria-current") === "location") return;
  for (const link of sectionLinks) link.removeAttribute("aria-current");
  sectionLinks[index].setAttribute("aria-current", "location");
}
window.addEventListener("scroll", markSection, { passive: true });
window.addEventListener("resize", markSection);
window.addEventListener("load", markSection);
