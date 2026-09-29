let gameState = null;
let csrfToken = null;
let busy = false;

const byId = (id) => document.getElementById(id);
const suitGlyphs = { c: "♣", d: "♦", h: "♥", s: "♠" };
const actionNames = {
  check: "Check", fold: "Fold",
  bet: (size) => `Bet ${size}`,
  call: "Call",
  raise: (size) => `Raise ${size}`,
};

function showError(message) {
  byId("error").textContent = message || "";
}

const actionVerbs = { fold: "folded", bet: "bet", call: "called", check: "checked", raise: "raised" };

// The most recent run of consecutive AI moves (since your last action, or
// since the hand was dealt) -- shown as a standalone banner so it's obvious
// what the AI just did without having to scan the full history panel.
function describeAiMoves(history) {
  const trailing = [];
  for (let i = history.length - 1; i >= 0; i--) {
    if (history[i].actor !== "AI") break;
    trailing.unshift(history[i]);
  }
  if (trailing.length === 0) return "";
  return `AI ${trailing.map((event) => actionVerbs[event.action] || event.action).join(", then ")}.`;
}

function cardElement(card, faceUp) {
  const div = document.createElement("div");
  if (!faceUp || !card) {
    div.className = "card card-back";
    div.textContent = "?";
    div.setAttribute("aria-label", "Hidden card");
    return div;
  }
  div.className = `card suit-${card.suit}`;
  const rank = document.createElement("span");
  rank.textContent = card.rank;
  const suit = document.createElement("span");
  suit.className = "suit";
  suit.textContent = suitGlyphs[card.suit] || card.suit;
  div.append(rank, suit);
  div.setAttribute("aria-label", `${card.rank} of ${card.suit}`);
  return div;
}

function renderCardRow(container, cards, faceUp, placeholders) {
  container.replaceChildren();
  for (const card of cards) container.append(cardElement(card, faceUp));
  for (let i = cards.length; i < placeholders; i++) {
    const slot = document.createElement("div");
    slot.className = "card-placeholder";
    container.append(slot);
  }
}

function render(state) {
  gameState = state;
  if (state.csrf_token) csrfToken = state.csrf_token;

  byId("hand-number").textContent = `Hand ${state.hand_number}`;
  byId("seat-label").textContent = `You are Player ${state.human_seat}${state.is_button ? " (button)" : ""}`;
  byId("street-label").textContent = state.round;
  byId("hands-completed").textContent = state.hands_completed;
  byId("net-chips").textContent = state.net_chips > 0 ? `+${state.net_chips}` : state.net_chips;
  byId("net-chips").classList.toggle("negative", state.net_chips < 0);
  byId("pot").textContent = state.pot;
  byId("human-contribution").textContent = `${state.human_contribution} chip${state.human_contribution === 1 ? "" : "s"} in`;
  byId("ai-contribution").textContent = `${state.ai_contribution} chip${state.ai_contribution === 1 ? "" : "s"} in`;
  byId("human-category").textContent = state.human_hand_category || "";
  byId("ai-category").textContent = state.ai_hand_category || "";
  byId("ai-move").textContent = describeAiMoves(state.history);

  renderCardRow(byId("human-cards"), state.human_hole_cards, true, 2);
  renderCardRow(byId("ai-cards"), state.ai_hole_cards || [], !!state.ai_hole_cards, 2);
  renderCardRow(byId("community-cards"), state.community_cards, true, 5);

  const streetOrder = ["Preflop", "Flop", "Turn", "River"];
  const history = byId("history");
  history.replaceChildren();
  if (state.history.length === 0) {
    const note = document.createElement("p");
    note.textContent = "Cards dealt.";
    history.append(note);
  } else {
    const byStreet = new Map();
    for (const event of state.history) {
      const label = streetOrder[event.street] ?? `Round ${event.street}`;
      if (!byStreet.has(label)) byStreet.set(label, []);
      byStreet.get(label).push(event);
    }
    for (const label of streetOrder) {
      if (!byStreet.has(label)) continue;
      const group = document.createElement("div");
      group.className = "street-group";
      const heading = document.createElement("h3");
      heading.textContent = label;
      const list = document.createElement("ol");
      for (const event of byStreet.get(label)) {
        const item = document.createElement("li");
        const verb = actionVerbs[event.action] || event.action;
        item.textContent = `${event.actor} ${verb}.`;
        list.append(item);
      }
      group.append(heading, list);
      history.append(group);
    }
  }

  const actions = byId("actions");
  actions.replaceChildren();
  for (const action of state.legal_actions) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `button ${action === "bet" || action === "call" || action === "raise" ? "button-primary" : "button-secondary"}`;
    const label = actionNames[action];
    button.textContent = typeof label === "function" ? label(action === "call" ? state.to_call : state.bet_size) : (label || action);
    button.disabled = busy;
    button.addEventListener("click", () => postGame("/api/action", { action, hand_number: state.hand_number, turn: state.turn }));
    actions.append(button);
  }

  const nextButton = byId("new-hand");
  nextButton.classList.toggle("hidden", !state.terminal);
  nextButton.disabled = busy;
  if (state.terminal) {
    byId("status-title").textContent = state.result > 0 ? "You won the hand" : state.result < 0 ? "The AI won the hand" : "The hand is tied";
    const reason = state.folded ? " The hand ended by fold." : "";
    byId("result-detail").textContent = `Your result: ${state.result > 0 ? "+" : ""}${state.result} net chip${Math.abs(state.result) === 1 ? "" : "s"}.${reason}`;
    byId("turn-help").textContent = "Deal another hand to try the other seat.";
  } else {
    byId("status-title").textContent = `Choose an action (${state.round})`;
    byId("result-detail").textContent = "The AI responds as soon as you act.";
    byId("turn-help").textContent = state.to_call > 0
      ? `Facing ${state.to_call} to call. Fold gives up the pot; Call matches it.`
      : "Nothing is owed. Check to see the next card for free, or bet to build the pot.";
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
