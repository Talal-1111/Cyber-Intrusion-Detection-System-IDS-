const btnNormal = document.getElementById("btnNormal");
const btnAttack = document.getElementById("btnAttack");
const btnUser = document.getElementById("btnUser");
const userInput = document.getElementById("userInput");
const resultCard = document.getElementById("resultCard");
const banner = document.getElementById("banner");

const SAMPLES = {
    normal: [
        "0,tcp,http,SF,199,420,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,30,32,0,0,0,0,1,0,0.09,255,255,1,0,0,0,0,0,0,0,normal,21"
    ],
    attack: [
        "0,tcp,private,REJ,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,121,19,0,0,1,1,0.16,0.06,0,255,19,0.07,0.07,0,0,0,0,1,1,neptune,21"
    ]
};

function extract41(line) {
    const p = line.split(",").map(x => x.trim());
    return p.slice(0, 41);
}

function showResult(isNormal, features) {
    resultCard.style.display = "block";
    banner.style.display = "block";

    banner.className = isNormal ? "normal" : "attack";
    banner.textContent = isNormal ? "✔ NORMAL TRAFFIC" : "⚠ ATTACK DETECTED";

    resultCard.innerHTML = `
        <h2 style="color:${isNormal ? '#00ff88' : '#ff4d6d'};">
            ${isNormal ? "NORMAL" : "ATTACK"}
        </h2>
        <code>${features.join(",")}</code>
    `;
}

async function predict(features) {
    const res = await fetch("/predict_raw", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ row: features })
    });

    return await res.json();
}

btnNormal.onclick = async () => {
    const sample = extract41(SAMPLES.normal[0]);
    const p = await predict(sample);
    showResult(p.label === "normal", sample);
};

btnAttack.onclick = async () => {
    const sample = extract41(SAMPLES.attack[0]);
    const p = await predict(sample);
    showResult(p.label === "normal", sample);
};

btnUser.onclick = async () => {
    const text = userInput.value.trim();
    const parts = text.split(",").map(x => x.trim());

    if (parts.length !== 41) {
        alert("You must enter EXACTLY 41 values.");
        return;
    }

    const p = await predict(parts);
    showResult(p.label === "normal", parts);
};
