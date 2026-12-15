document.addEventListener("DOMContentLoaded", function () {
  var textarea = document.getElementById("question");
  var form = textarea && textarea.form;

  document.querySelectorAll("[data-prompt]").forEach(function (button) {
    button.addEventListener("click", function () {
      if (!textarea) return;
      textarea.value = button.dataset.prompt;
      textarea.focus();
      textarea.dispatchEvent(new Event("input"));
    });
  });

  if (textarea) {
    var resize = function () {
      textarea.style.height = "auto";
      textarea.style.height = Math.min(textarea.scrollHeight, 150) + "px";
    };

    textarea.addEventListener("input", resize);
    textarea.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (form && textarea.value.trim()) form.requestSubmit();
      }
    });
    resize();
  }

  document.addEventListener("keydown", function (event) {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      var newChat = document.querySelector(".new-chat");
      if (newChat) newChat.closest("form").requestSubmit();
    }
  });

  var conversation = document.getElementById("conversation");
  if (conversation && conversation.querySelector(".message-list")) {
    conversation.scrollTop = conversation.scrollHeight;
  }
});
