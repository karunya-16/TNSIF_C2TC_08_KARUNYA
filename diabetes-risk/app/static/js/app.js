/* Diabetes Risk Assessment - client-side behaviour (no inline scripts: CSP friendly).
   Responsibilities:
   - mobile navigation toggle
   - adaptive assessment form: show/hide the correct pathway panel and
     disable inputs in hidden panels so they are not submitted
   - submit loading indicator
   - history page: enable compare only when exactly two records are selected
   - confirmation prompts for destructive actions
   - Chart.js rendering for the model-performance dashboard
*/
(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    initNav();
    initAssessForm();
    initConfirmPrompts();
    initCompareForm();
    initPerformanceCharts();
  });

  /* ---------------------------------------------------------------- nav */
  function initNav() {
    var toggle = document.querySelector("[data-nav-toggle]");
    var nav = document.getElementById("primary-nav");
    if (!toggle || !nav) return;
    toggle.addEventListener("click", function () {
      var open = nav.classList.toggle("open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
    nav.addEventListener("click", function (event) {
      if (event.target && event.target.tagName === "A" && window.innerWidth <= 760) {
        nav.classList.remove("open");
        toggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  /* -------------------------------------------------------- assess form */
  function initAssessForm() {
    var form = document.querySelector("[data-assess-form]");
    if (!form) return;

    var genderInputs = form.querySelectorAll('input[name="gender"]');
    var pregInputs = form.querySelectorAll('input[name="pregnant"]');
    var pregQuestion = document.getElementById("pregnancy-question");
    var panels = {
      pima: document.getElementById("panel-pima"),
      nhanes: document.getElementById("panel-nhanes"),
      pregnancy: document.getElementById("panel-pregnancy")
    };

    function selected(name) {
      var el = form.querySelector('input[name="' + name + '"]:checked');
      return el ? el.value : "";
    }

    function applyPathway() {
      var gender = selected("gender");
      var isFemale = gender === "female";
      if (!isFemale) {
        // Men cannot be pregnant: force "no" and disable the pregnancy question.
        pregInputs.forEach(function (input) {
          input.checked = (input.value === "no");
          input.disabled = true;
        });
        if (pregQuestion) {
          pregQuestion.style.opacity = "0.55";
          pregQuestion.setAttribute("aria-disabled", "true");
        }
      } else {
        pregInputs.forEach(function (input) {
          input.disabled = false;
        });
        if (pregQuestion) {
          pregQuestion.style.opacity = "";
          pregQuestion.removeAttribute("aria-disabled");
        }
      }

      var pregnant = isFemale && selected("pregnant") === "yes";
      var active = pregnant ? "pregnancy" : (isFemale ? "pima" : "nhanes");

      Object.keys(panels).forEach(function (key) {
        var panel = panels[key];
        if (!panel) return;
        var show = key === active;
        panel.classList.toggle("pathway-hidden", !show);
        panel.hidden = !show;
        // Disabled controls are not submitted and are ignored by browser validation.
        panel.querySelectorAll("input, select, textarea").forEach(function (el) {
          el.disabled = !show;
        });
      });
    }

    genderInputs.forEach(function (input) { input.addEventListener("change", applyPathway); });
    pregInputs.forEach(function (input) { input.addEventListener("change", applyPathway); });
    applyPathway();

    // Loading state on submit (only when the browser considers the form valid).
    form.addEventListener("submit", function (event) {
      if (form.dataset.submitting === "1") {
        event.preventDefault();
        return;
      }
      form.dataset.submitting = "1";
      var btn = form.querySelector("[data-submit-btn]");
      var note = document.getElementById("loading-note");
      if (btn) {
        btn.classList.add("is-loading");
        btn.setAttribute("aria-busy", "true");
      }
      if (note) note.classList.add("is-visible");
    });

    // Clear client-side error styling when the user edits a field.
    form.addEventListener("input", function (event) {
      var el = event.target;
      if (!el || !el.classList) return;
      el.classList.remove("has-error");
    });
  }

  /* ------------------------------------------------ confirm before delete */
  function initConfirmPrompts() {
    document.querySelectorAll("form[data-confirm]").forEach(function (form) {
      form.addEventListener("submit", function (event) {
        if (!window.confirm(form.getAttribute("data-confirm"))) {
          event.preventDefault();
        }
      });
    });
  }

  /* ------------------------------------------------------ history compare */
  function initCompareForm() {
    var form = document.querySelector("[data-compare-form]");
    if (!form) return;
    var checks = Array.prototype.slice.call(form.querySelectorAll("[data-compare-check]"));
    var btn = document.getElementById("compare-btn");
    var counter = document.getElementById("compare-count");

    function update(source) {
      var picked = checks.filter(function (c) { return c.checked; });
      if (picked.length > 2 && source) {
        // Keep the two most recently ticked boxes; untick the older extra one.
        picked.sort(function (a, b) {
          return (b.dataset.tickedAt ? Number(b.dataset.tickedAt) : 0) - (a.dataset.tickedAt ? Number(a.dataset.tickedAt) : 0);
        });
        picked.slice(2).forEach(function (c) {
          c.checked = false;
          var row = c.closest("tr");
          if (row) row.classList.remove("selected-row");
        });
        picked = picked.slice(0, 2);
      }
      checks.forEach(function (c) {
        var row = c.closest("tr");
        if (row) row.classList.toggle("selected-row", c.checked);
      });
      if (counter) counter.textContent = picked.length + " of 2 selected";
      if (btn) btn.disabled = picked.length !== 2;
    }

    checks.forEach(function (c) {
      c.addEventListener("change", function () {
        if (c.checked) c.dataset.tickedAt = String(Date.now());
        update(c);
      });
    });
    update(null);
  }

  /* --------------------------------------------------- performance charts */
  function initPerformanceCharts() {
    if (typeof window.Chart === "undefined") return;
    var nodes = document.querySelectorAll('script[type="application/json"][id^="perf-chart-data-"]');
    if (!nodes.length) return;

    var selectedLabels = function (labels, flags) {
      return labels.map(function (label, i) { return flags[i] ? "★ " + label : label; });
    };

    nodes.forEach(function (node) {
      var canvasId = node.id.replace("perf-chart-data-", "perf-chart-");
      var canvas = document.getElementById(canvasId);
      if (!canvas) return;
      var data;
      try {
        data = JSON.parse(node.textContent);
      } catch (err) {
        return;
      }
      var labels = selectedLabels(data.labels || [], data.selected || []);
      var barColors = (data.selected || []).map(function (sel) {
        return sel ? "#0f766e" : "rgba(14, 116, 144, 0.55)";
      });
      var barColorsPr = (data.selected || []).map(function (sel) {
        return sel ? "#d97706" : "rgba(148, 163, 184, 0.65)";
      });

      new window.Chart(canvas.getContext("2d"), {
        type: "bar",
        data: {
          labels: labels,
          datasets: [
            {
              label: "CV ROC-AUC",
              data: data.roc,
              backgroundColor: barColors,
              borderColor: barColors,
              borderWidth: 0,
              borderRadius: 4,
              barPercentage: 0.82,
              categoryPercentage: 0.78
            },
            {
              label: "CV PR-AUC",
              data: data.pr,
              backgroundColor: barColorsPr,
              borderColor: barColorsPr,
              borderWidth: 0,
              borderRadius: 4,
              barPercentage: 0.82,
              categoryPercentage: 0.78
            }
          ]
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 350 },
          scales: {
            x: {
              min: 0.4,
              max: 1.0,
              ticks: { color: "#475569", font: { size: 11 } },
              grid: { color: "#e9eff4" },
              title: { display: true, text: "Cross-validated score (training folds only)", color: "#475569", font: { size: 11 } }
            },
            y: {
              ticks: { color: "#0f172a", font: { size: 11.5 }, autoSkip: false },
              grid: { display: false }
            }
          },
          plugins: {
            legend: {
              position: "bottom",
              labels: { boxWidth: 12, boxHeight: 12, color: "#334155", font: { size: 11.5 } }
            },
            tooltip: {
              callbacks: {
                label: function (ctx) {
                  var value = ctx.parsed.x;
                  return ctx.dataset.label + ": " + (value === null || value === undefined ? "-" : value.toFixed(4));
                }
              }
            }
          }
        }
      });
      // Give the chart a fixed responsive height inside .chart-box
      var box = canvas.parentElement;
      if (box) {
        box.style.height = Math.max(300, (data.labels || []).length * 34 + 90) + "px";
        box.style.minHeight = "300px";
      }
    });
  }
})();
