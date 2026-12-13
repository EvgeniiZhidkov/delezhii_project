"use strict";

get("worked-round-robin-method").replaceChildren(algorithmButton("Round-Robin", "goods"));

const exampleToggle = get("example-toggle");
const initialVerdict = get("example-verdict").textContent;
let puzzleRemoved = false;
exampleToggle.hidden = false;
exampleToggle.addEventListener("click", () => {
  puzzleRemoved = !puzzleRemoved;
  exampleToggle.setAttribute("aria-pressed", String(puzzleRemoved));
  exampleToggle.textContent = puzzleRemoved ? "Вернуть пазл" : "Убрать пазл";
  get("example-extra").setAttribute("data-removed", String(puzzleRemoved));
  get("example-verdict").textContent = puzzleRemoved
    ? "Без пазла набор Бори стоит 2 балла, а книга Ани — 3. Для Ани условие EF1 выполнено. Чтобы проверить весь делёж, нужны и оценки Бори."
    : initialVerdict;
});
