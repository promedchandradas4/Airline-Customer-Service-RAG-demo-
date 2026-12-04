const form = document.querySelector("#chat-form");
const questionInput = document.querySelector("#question");
const messages = document.querySelector("#messages");
const sendButton = document.querySelector("#send-button");
const characterCount = document.querySelector("#character-count");
const apiStatus = document.querySelector("#api-status");
const apiKeyInput = document.querySelector("#api-key");

function scrollToLatest() {
  messages.scrollTop = messages.scrollHeight;
}

function makeMessage(role, text) {
  const article = document.createElement("article");
  article.className = `message ${role}-message`;

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "user" ? "You" : "✦";

  const body = document.createElement("div");
  body.className = "message-body";
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  body.append(paragraph);
  article.append(avatar, body);
  messages.append(article);
  scrollToLatest();
  return { article, body };
}

function showAnswer(payload) {
  const { article, body } = makeMessage(
    "assistant",
    typeof payload.answer === "string" ? payload.answer : "Sorry, I couldn't read the answer from the API."
  );
  const badge = document.createElement("span");
  badge.className = `answer-badge${payload.confident ? "" : " is-uncertain"}`;
  badge.textContent = payload.confident ? "Policy-based answer" : "Not found in available policy";
  body.prepend(badge);

  if (Array.isArray(payload.sources) && payload.sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources";
    const summary = document.createElement("summary");
    summary.textContent = `Sources (${payload.sources.length})`;
    const list = document.createElement("ul");

    for (const source of payload.sources) {
      const item = document.createElement("li");
      const documentName = document.createElement("span");
      documentName.className = "source-document";
      documentName.textContent = `${source.document || "Policy"} · ${source.section || "Section"}`;
      const sourceId = document.createElement("span");
      sourceId.className = "source-id";
      sourceId.textContent = source.id || "";
      item.append(documentName, sourceId);
      list.append(item);
    }

    details.append(summary, list);
    body.append(details);
  }

  article.setAttribute("aria-label", payload.confident ? "Grounded answer" : "Uncertain answer");
  scrollToLatest();
}

function showError(message) {
  const { article } = makeMessage("assistant", message);
  article.classList.add("error-message");
}

function showTyping() {
  const { article, body } = makeMessage("assistant", "");
  article.classList.add("typing-message");
  article.setAttribute("aria-label", "Answer is being prepared");
  const indicator = document.createElement("span");
  indicator.className = "typing-indicator";
  indicator.append("Checking airline policy ");
  for (let i = 0; i < 3; i += 1) {
    indicator.append(document.createElement("span"));
  }
  body.replaceChildren(indicator);
  return article;
}

async function checkApi() {
  try {
    const response = await fetch("/health");
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const health = await response.json();
    apiStatus.classList.remove("is-offline");
    apiStatus.classList.add("is-online");
    apiStatus.lastChild.textContent = ` API connected · ${health.chunks} sections`;
  } catch {
    apiStatus.classList.remove("is-online");
    apiStatus.classList.add("is-offline");
    apiStatus.lastChild.textContent = " API unavailable · Start backend";
  }
}

async function ask(question) {
  const headers = { "Content-Type": "application/json" };
  const apiKey = apiKeyInput.value.trim();
  if (apiKey) {
    headers["X-API-Key"] = apiKey;
  }

  const response = await fetch("/ask", {
    method: "POST",
    headers,
    body: JSON.stringify({ question }),
  });
  let payload;
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : `Request failed (${response.status})`;
    throw new Error(response.status === 401 ? "The API key is incorrect. Check the API key settings." : detail);
  }
  if (typeof payload.answer !== "string") {
    throw new Error("The API returned an invalid answer.");
  }
  return payload;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (question.length < 3 || sendButton.disabled) {
    return;
  }

  makeMessage("user", question);
  questionInput.value = "";
  characterCount.textContent = "0 / 500 characters · English works best";
  sendButton.disabled = true;
  const typing = showTyping();

  try {
    showAnswer(await ask(question));
  } catch (error) {
    const message = error instanceof TypeError
      ? "Cannot reach the backend. Start the API server, then open this page from http://127.0.0.1:8000."
      : error instanceof Error ? error.message : "The request could not be completed.";
    showError(message);
  } finally {
    typing.remove();
    sendButton.disabled = false;
    questionInput.focus();
    scrollToLatest();
  }
});

questionInput.addEventListener("input", () => {
  characterCount.textContent = `${questionInput.value.length} / 500 characters · English works best`;
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.question || "";
    characterCount.textContent = `${questionInput.value.length} / 500 characters · English works best`;
    form.requestSubmit();
  });
});

checkApi();
