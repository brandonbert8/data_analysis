const chatQuestion = document.querySelector('#chat-question');
for (const suggestion of document.querySelectorAll('[data-chat-question]')) {
  suggestion.addEventListener('click', () => {
    if (chatQuestion) {
      chatQuestion.value = suggestion.dataset.chatQuestion;
      chatQuestion.focus();
    }
  });
}
chatQuestion?.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    // Safari puede terminar la composición antes de entregar el Enter al manejador.
    if (event.isComposing || event.keyCode === 229) return;
    chatQuestion.form.requestSubmit();
  }
});
for (const form of document.querySelectorAll('[data-chat-form]')) {
  form.addEventListener('submit', (event) => {
    if (form.dataset.sending === 'true') {
      event.preventDefault();
      return;
    }
    form.dataset.sending = 'true';
    form.setAttribute('aria-busy', 'true');
    const button = form.querySelector('button[type=submit]');
    button.dataset.originalLabel = button.textContent;
    button.textContent = 'Consultando fuentes…';
    button.disabled = true;
    form.querySelector('[data-chat-progress]').hidden = false;
  });
}
window.addEventListener('pageshow', () => {
  for (const form of document.querySelectorAll('[data-chat-form]')) {
    if (!form.dataset.sending) continue;
    delete form.dataset.sending;
    form.removeAttribute('aria-busy');
    const button = form.querySelector('button[type=submit]');
    button.textContent = button.dataset.originalLabel;
    button.disabled = false;
    form.querySelector('[data-chat-progress]').hidden = true;
  }
});
// Las citas abren los desplegables antes de desplazar el navegador a la fuente.
for (const citation of document.querySelectorAll('.chat-answer a[href^="#source-"]')) {
  citation.addEventListener('click', () => {
    const target = document.getElementById(citation.getAttribute('href').slice(1));
    for (let node = target?.parentElement; node; node = node.parentElement) {
      if (node instanceof HTMLDetailsElement) node.open = true;
    }
  });
}
