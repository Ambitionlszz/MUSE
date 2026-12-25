(() => {
  "use strict";

  const root = document.getElementById("demo-viz");
  if (!root) return;

  // Extracted from results/slices.csv: group, samples, valid users, valid
  // impressions, then full-precision GAUC in the order below.
  const models = ["MUSE", "SIM-Hard", "SIM-Soft", "DIN", "DIEN"];
  const slices = {
    train_item_exposure: [
      ["unseen (0)", 602761, 34279, 127918, 0.5876097433068431, 0.5812626162653645, 0.5827832530957018, 0.5648412754531146, 0.516116217152135],
      ["1-4", 1273662, 90754, 386172, 0.5860684563433449, 0.5817395196735329, 0.5822656664299002, 0.5667375611614303, 0.5248031345926559],
      ["5-19", 2765812, 214532, 1079501, 0.5881175018588836, 0.5844976162780481, 0.5835045917985855, 0.5730058488184518, 0.5478106897903443],
      ["20-99", 6114550, 463422, 3232468, 0.5964359233976476, 0.5944703654119137, 0.5937349529266912, 0.5872536016773835, 0.5727309062322198],
      ["100-499", 6549877, 469355, 3526574, 0.6099883125082727, 0.6101728216697461, 0.6092578863348979, 0.6057619731677475, 0.5935214626497695],
      ["500+", 5672803, 337701, 2591716, 0.634719301701402, 0.6354631268587594, 0.6343948665368606, 0.6312271331728622, 0.6238031986815159]
    ],
    pre_gsu_history_length: [
      ["0", 14341, 690, 8464, 0.5902437061228989, 0.5902772271833847, 0.5892006341822622, 0.5884080620549875, 0.5808248632978611],
      ["1-49", 44990, 2232, 23500, 0.5888273331026277, 0.5907692140120603, 0.5921589023230769, 0.5913589667917881, 0.5726867503454477],
      ["50-199", 111973, 6003, 70425, 0.6112250530510347, 0.6112256196029437, 0.6091812169893882, 0.6071255407499435, 0.5828450323998647],
      ["200-499", 168705, 9553, 112402, 0.615323290179037, 0.6136190496362639, 0.6140945217217706, 0.6097254288032251, 0.582351216482542],
      ["500-999", 228332, 13075, 157552, 0.6136363266907651, 0.6113667757417075, 0.6107971307561417, 0.6056056556418155, 0.5790533800418713],
      ["1000", 22411124, 1109653, 16988831, 0.6149353719453405, 0.6138560182966295, 0.6130773949947711, 0.6080459613373786, 0.5920230501389849]
    ]
  };

  const copy = {
    en: {
      group: "Group by", baseline: "Baseline", unseen: "Unseen (0)",
      train_item_exposure: "Item exposure", pre_gsu_history_length: "History length",
      exposureAxis: "Exposures", historyAxis: "History",
      samples: "Test impressions", share: "Share of test set",
      users: "Valid users", impressions: "Valid impressions"
    },
    zh: {
      group: "分组方式", baseline: "对照模型", unseen: "未曝光 (0)",
      train_item_exposure: "商品曝光次数", pre_gsu_history_length: "历史长度",
      exposureAxis: "曝光次数", historyAxis: "历史长度",
      samples: "测试样本数", share: "占测试集比例",
      users: "有效用户数", impressions: "有效曝光数"
    }
  };

  const dimensions = Object.keys(slices);
  const selected = { train_item_exposure: 0, pre_gsu_history_length: 0 };
  let dimension = dimensions[0];
  let labels;
  let rows;

  root.innerHTML = `
    <div class="dv-tools">
      <div class="dv-modes" role="radiogroup">
        ${dimensions.map(key => `
          <label>
            <input type="radio" name="dv-dimension" value="${key}" ${key === dimension ? "checked" : ""}>
            <span></span>
          </label>`).join("")}
      </div>
      <label class="dv-formula">
        <span>ΔGAUC = MUSE −</span>
        <select>${models.slice(1).map(name => `<option>${name}</option>`).join("")}</select>
      </label>
    </div>
    <div class="dv-body">
      <div class="dv-plot" role="radiogroup">
        <div class="dv-axis" aria-hidden="true">
          <span></span><span class="dv-ticks"></span><span>ΔGAUC</span>
        </div>
        ${slices[dimension].map((_, i) => `
          <label class="dv-choice">
            <input type="radio" name="dv-slice" value="${i}">
            <span class="dv-row">
              <span></span><span class="dv-track" aria-hidden="true"></span><span class="dv-delta"></span>
            </span>
          </label>`).join("")}
      </div>
      <div class="dv-detail" aria-live="polite" aria-atomic="true"></div>
    </div>`;

  const modes = root.querySelector(".dv-modes");
  const baseline = root.querySelector("select");
  const plot = root.querySelector(".dv-plot");
  const choices = plot.querySelectorAll(".dv-choice");
  const detail = root.querySelector(".dv-detail");

  function showSelection() {
    const { name, delta, sign, scores, digits, samples, users, impressions } = rows[selected[dimension]];
    const total = rows.reduce((sum, row) => sum + row.samples, 0);
    const count = value => value.toLocaleString("en-US");
    detail.dataset.sign = sign;
    detail.innerHTML = `
      <div class="dv-scores">
        <div class="dv-summary"><strong>${name}</strong><span class="dv-delta">${delta}</span></div>
        <dl>
          <dt>MUSE GAUC</dt><dd>${scores[0].toFixed(digits)}</dd>
          <dt>${baseline.value} GAUC</dt><dd>${scores[baseline.selectedIndex + 1].toFixed(digits)}</dd>
        </dl>
      </div>
      <dl>
        <dt>${labels.samples}</dt><dd>${count(samples)}</dd>
        <dt>${labels.share}</dt><dd>${(100 * samples / total).toFixed(2)}%</dd>
        <dt>${labels.impressions}</dt><dd>${count(impressions)}</dd>
        <dt>${labels.users}</dt><dd>${count(users)}</dd>
      </dl>`;
  }

  function draw() {
    rows = slices[dimension].map(([group, samples, users, impressions, ...scores]) => {
      const name = group === "unseen (0)" ? labels.unseen : group.replace("-", "–");
      const diff = scores[0] - scores[baseline.selectedIndex + 1];
      // Keep the sign and magnitude of sub-0.00001 differences visible.
      const digits = Math.abs(diff) < 0.00001 ? 8 : 5;
      const sign = diff < 0 ? "negative" : "positive";
      const delta = (diff < 0 ? "−" : "+") + Math.abs(diff).toFixed(digits);
      return { name, samples, users, impressions, scores, diff, digits, sign, delta };
    });

    const diffs = rows.map(row => row.diff);
    const low = Math.min(0, ...diffs);
    const high = Math.max(0, ...diffs);
    const step = [0.001, 0.002, 0.005, 0.01, 0.02].find(unit => 5 * unit >= high - low);
    const first = Math.floor(low / step);
    const last = Math.ceil(high / step);
    const position = tick => 100 * (tick - first) / (last - first);
    const ticks = [];
    for (let tick = first; tick <= last; tick++) {
      const value = tick ? (tick * step).toFixed(step < 0.01 ? 3 : 2).replace("-", "−") : "0";
      ticks.push(`<span class="${tick ? "" : "dv-zero"}" style="left:${position(tick)}%">${value}</span>`);
    }

    plot.setAttribute("aria-label", `${labels[dimension]}: GAUC, MUSE − ${baseline.value}`);
    plot.querySelector(".dv-axis > span").textContent =
      dimension === "train_item_exposure" ? labels.exposureAxis : labels.historyAxis;
    plot.querySelector(".dv-ticks").innerHTML = ticks.join("");
    choices.forEach((choice, i) => {
      const { name, delta, diff, sign } = rows[i];
      const radio = choice.querySelector("input");
      radio.checked = i === selected[dimension];
      radio.setAttribute("aria-label", `${name}, ΔGAUC ${delta}`);
      choice.dataset.sign = sign;
      choice.querySelector(".dv-row > span").textContent = name;
      choice.querySelector(".dv-delta").textContent = delta;
      choice.style.setProperty("--dv-start", position(Math.min(0, diff / step)) + "%");
      choice.style.setProperty("--dv-size", 100 * Math.abs(diff) / (step * (last - first)) + "%");
    });
    showSelection();
  }

  function translate() {
    labels = document.documentElement.lang.startsWith("zh") ? copy.zh : copy.en;
    modes.setAttribute("aria-label", labels.group);
    modes.querySelectorAll("input").forEach(input => {
      input.nextElementSibling.textContent = labels[input.value];
    });
    baseline.setAttribute("aria-label", labels.baseline);
    draw();
  }

  modes.addEventListener("change", event => {
    dimension = event.target.value;
    draw();
  });
  baseline.addEventListener("change", draw);
  plot.addEventListener("change", event => {
    selected[dimension] = Number(event.target.value);
    showSelection();
  });
  window.addEventListener("project-language", translate);
  translate();
})();
