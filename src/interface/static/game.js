let gameState = null;
let csrfToken = null;
let busy = false;

const byId = (id) => document.getElementById(id);
const actionNames = { check: "Check", bet: "Bet 1", fold: "Fold", call: "Call 1" };

function showError(message) {
  byId("error").textContent = message || "";
}

function render(state) {
  gameState = state;
  if (state.csrf_token) csrfToken = state.csrf_token;
  byId("hand-number").textContent = `Hand ${state.hand_number}`;
  byId("seat-label").textContent = `You are Player ${state.human_seat}`;
  byId("hands-completed").textContent = state.hands_completed;
  byId("net-chips").textContent = state.net_chips > 0 ? `+${state.net_chips}` : state.net_chips;
  byId("net-chips").classList.toggle("negative", state.net_chips < 0);
  byId("pot").textContent = state.pot;
  byId("human-contribution").textContent = `${state.human_contribution} chip${state.human_contribution === 1 ? "" : "s"} in`;
  byId("ai-contribution").textContent = `${state.ai_contribution} chip${state.ai_contribution === 1 ? "" : "s"} in`;
  byId("human-card").textContent = state.human_card[0];
  byId("human-card").setAttribute("aria-label", `Your card: ${state.human_card}`);
  byId("ai-card").textContent = state.ai_card ? state.ai_card[0] : "?";
  byId("ai-card").setAttribute("aria-label", state.ai_card ? `AI card: ${state.ai_card}` : "AI card hidden");
  byId("ai-card").classList.toggle("card-back", !state.ai_card);

  const history = byId("history");
  history.replaceChildren();
  if (state.history.length === 0) {
    const item = document.createElement("li");
    item.textContent = "Cards dealt. You act first.";
    history.append(item);
  } else {
    for (const event of state.history) {
      const item = document.createElement("li");
      item.textContent = `${event.actor} ${event.action === "fold" ? "folded" : event.action === "bet" ? "bet" : event.action === "call" ? "called" : "checked"}.`;
      history.append(item);
    }
  }

  const actions = byId("actions");
  actions.replaceChildren();
  for (const action of state.legal_actions) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `button ${action === "bet" || action === "call" ? "button-primary" : "button-secondary"}`;
    button.textContent = actionNames[action] || action;
    button.disabled = busy;
    button.addEventListener("click", () => postGame("/api/action", { action, hand_number: state.hand_number, turn: state.turn }));
    actions.append(button);
  }

  const nextButton = byId("new-hand");
  nextButton.classList.toggle("hidden", !state.terminal);
  nextButton.disabled = busy;
  if (state.terminal) {
    byId("status-title").textContent = state.result > 0 ? "You won the hand" : state.result < 0 ? "The AI won the hand" : "The hand is tied";
    byId("result-detail").textContent = `Your result: ${state.result > 0 ? "+" : ""}${state.result} net chip${Math.abs(state.result) === 1 ? "" : "s"}.`;
    byId("turn-help").textContent = "Deal another hand to try the other seat.";
  } else {
    byId("status-title").textContent = "Choose an action";
    byId("result-detail").textContent = "The AI responds as soon as you act.";
    byId("turn-help").textContent = state.legal_actions.includes("check")
      ? "Check adds nothing to the pot. Bet adds one chip and asks the AI to fold or call."
      : "Fold gives up this pot. Call adds one chip to match the bet and reveals the cards.";
  }
}

async function postGame(path, data) {
  if (busy) return;
  busy = true;
  showError("");
  if (gameState) render(gameState);
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": csrfToken },
      body: JSON.stringify(data),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "The action could not be completed.");
    gameState = payload;
  } catch (error) {
    showError(error.message);
  } finally {
    busy = false;
    if (gameState) render(gameState);
  }
}

byId("new-hand").addEventListener("click", () => {
  if (gameState) postGame("/api/new-hand", { hand_number: gameState.hand_number });
});

fetch("/api/state")
  .then(async (response) => {
    if (!response.ok) throw new Error("The game could not be loaded.");
    return response.json();
  })
  .then(render)
  .catch((error) => showError(error.message));
