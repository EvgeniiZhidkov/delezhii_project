"use strict";

get("worked-round-robin-method").replaceChildren(algorithmButton("Round-Robin", "goods"));

const exampleToggle = get("example-toggle");
let puzzleRemoved = false;
exampleToggle.hidden = false;
exampleToggle.addEventListener("click", () => {
  puzzleRemoved = !puzzleRemoved;
  exampleToggle.setAttribute("aria-pressed", String(puzzleRemoved));
  exampleToggle.textContent = puzzleRemoved ? "Вернуть пазл" : "Убрать пазл";
  get("example-extra").setAttribute("data-removed", String(puzzleRemoved));
  get("example-verdict").textContent = puzzleRemoved
    ? "Без пазла набор Бори стоит 2 балла, а книга Ани — 3. Аня больше не завидует Боре."
    : "По оценкам Ани, у Бори 4 балла, а у неё 3. Аня завидует Боре.";
});
