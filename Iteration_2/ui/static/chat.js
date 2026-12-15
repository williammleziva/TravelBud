document.addEventListener("DOMContentLoaded", function () {
  var textarea = document.getElementById("question");
  var form = textarea && textarea.form;
  var conversation = document.getElementById("conversation");
  var devToggle = document.getElementById("dev-toggle");
  var submitting = false;

  if (devToggle) {
    try {
      devToggle.checked = localStorage.getItem("travelbud-dev-mode") === "1";
    } catch (error) {
      console.warn("Could not read the dev display preference.", error);
    }
    document.body.classList.toggle("dev-mode", devToggle.checked);
    devToggle.addEventListener("change", function () {
      document.body.classList.toggle("dev-mode", devToggle.checked);
      try {
        localStorage.setItem("travelbud-dev-mode", devToggle.checked ? "1" : "0");
      } catch (error) {
        console.warn("Could not save the dev display preference.", error);
      }
    });
  }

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
      if (newChat && !newChat.disabled) newChat.closest("form").requestSubmit();
    }
  });

  if (conversation && conversation.querySelector(".message-list")) {
    conversation.scrollTop = conversation.scrollHeight;
  }

  if (form && textarea && conversation && window.fetch) {
    form.addEventListener("submit", function (event) {
      if (submitting) {
        event.preventDefault();
        return;
      }
      var question = textarea.value.trim();
      if (!question) return;
      event.preventDefault();
      submitting = true;

      var data = new FormData(form);
      var sendButton = form.querySelector(".send-button");
      var newButtons = document.querySelectorAll(".new-chat, .mobile-new");
      var errorBanner = document.querySelector(".error-banner");
      var statusLabel = document.querySelector(".status-label");
      var welcome = conversation.querySelector(".welcome");
      var list = conversation.querySelector(".message-list");
      var createdList = !list;
      var events = [];
      var seen = 0;
      var polling = false;
      var progressWarning = null;
      if (!list) {
        list = document.createElement("div");
        list.className = "message-list";
        conversation.appendChild(list);
      }
      if (welcome) welcome.hidden = true;

      var user = document.createElement("article");
      user.className = "message-row user";
      var content = document.createElement("div");
      content.className = "message-content";
      var meta = document.createElement("div");
      meta.className = "message-meta";
      var label = document.createElement("strong");
      label.textContent = "You";
      meta.appendChild(label);
      var bubble = document.createElement("div");
      bubble.className = "message-bubble";
      bubble.textContent = question;
      content.appendChild(meta);
      content.appendChild(bubble);
      var avatar = document.createElement("div");
      avatar.className = "avatar user-avatar";
      avatar.setAttribute("aria-hidden", "true");
      avatar.textContent = "Y";
      user.appendChild(content);
      user.appendChild(avatar);
      list.appendChild(user);

      var indicator = document.createElement("div");
      indicator.className = "processing-indicator";
      indicator.setAttribute("role", "status");
      indicator.textContent = "TravelBud is working...";
      list.appendChild(indicator);
      if (statusLabel) statusLabel.textContent = "Working...";
      conversation.setAttribute("aria-busy", "true");
      conversation.scrollTop = conversation.scrollHeight;
      textarea.disabled = true;
      sendButton.disabled = true;
      newButtons.forEach(function (button) { button.disabled = true; });
      errorBanner.hidden = true;

      var timer = setInterval(function () {
        if (polling || !submitting) return;
        polling = true;
        fetch(form.dataset.progressUrl, { credentials: "same-origin", cache: "no-store" })
          .then(function (response) {
            if (!response.ok) throw new Error("Progress request failed");
            return response.json();
          })
          .then(function (progress) {
            if (!submitting) return;
            if (!Array.isArray(progress.events)) throw new Error("Invalid progress response");
            if (progressWarning) {
              progressWarning.remove();
              progressWarning = null;
            }
            progress.events.slice(seen).forEach(function (event) {
              if (!event || (event.role !== "tool" && event.role !== "summary") || typeof event.content !== "string") {
                throw new Error("Invalid progress event");
              }
              var line = document.createElement("div");
              line.className = event.role === "summary" ? "tool-event summary-event" : "tool-event";
              if (event.role === "tool" && typeof event.arguments !== "string") {
                throw new Error("Invalid tool arguments");
              }
              line.textContent = event.role === "summary"
                ? "Summary: " + event.content
                : "Tool: " + event.content + " " + event.arguments;
              list.insertBefore(line, indicator);
              events.push(line);
            });
            seen = progress.events.length;
            conversation.scrollTop = conversation.scrollHeight;
          })
          .catch(function (error) {
            if (!submitting || progressWarning) return;
            console.warn("Could not retrieve live Dev updates.", error);
            progressWarning = document.createElement("div");
            progressWarning.className = "tool-event";
            progressWarning.textContent = "Live Dev updates unavailable.";
            list.insertBefore(progressWarning, indicator);
          })
          .finally(function () { polling = false; });
      }, 400);

      function showFailure(message) {
        submitting = false;
        clearInterval(timer);
        user.remove();
        indicator.remove();
        events.forEach(function (line) { line.remove(); });
        if (progressWarning) progressWarning.remove();
        if (createdList) list.remove();
        if (welcome) welcome.hidden = false;
        conversation.removeAttribute("aria-busy");
        if (statusLabel) statusLabel.textContent = "Ready to help";
        textarea.disabled = false;
        sendButton.disabled = false;
        newButtons.forEach(function (button) { button.disabled = false; });
        errorBanner.textContent = message;
        errorBanner.hidden = false;
        textarea.focus();
      }

      fetch(form.action, { method: "POST", body: data, credentials: "same-origin" })
        .then(function (response) {
          if (response.ok && response.redirected) {
            clearInterval(timer);
            window.location.assign(response.url);
            return;
          }
          return response.text().then(function (html) {
            var page = new DOMParser().parseFromString(html, "text/html");
            var error = page.querySelector(".error-banner");
            showFailure(error && error.textContent.trim() || "TravelBud could not complete your request. Please try again.");
          });
        })
        .catch(function (error) {
          console.error("Chat request failed.", error);
          showFailure("Connection lost. Refresh the page to check for an answer before retrying.");
        });
    });
  }
});
