/* ═══════════════════════════════════════════════════════════════════════════
   MATIS Dashboard — Real-time WebSocket client + DOM updates
   ═══════════════════════════════════════════════════════════════════════════ */

// ── State ───────────────────────────────────────────────────────────────────
let ws = null;
let reconnectTimer = null;
let countdownTimer = null;
let lastUpdate = 0;
let loopInterval = 60;
let selectedSymbol = null;
let equityHistory = [];
let priceHistory = {};

// ── WebSocket Connection ────────────────────────────────────────────────────
function connectWS() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${protocol}//${location.host}/ws`);

    ws.onopen = () => {
        document.getElementById('wsStatus').classList.add('connected');
        document.getElementById('wsLabel').textContent = 'Connected';
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        updateDashboard(data);
    };

    ws.onclose = () => {
        document.getElementById('wsStatus').classList.remove('connected');
        document.getElementById('wsLabel').textContent = 'Reconnecting...';
        clearTimeout(reconnectTimer);
        reconnectTimer = setTimeout(connectWS, 3000);
    };

    ws.onerror = () => ws.close();
}

// ── Main Update ─────────────────────────────────────────────────────────────
function updateDashboard(data) {
    lastUpdate = Date.now();
    if (data.system) updateSystem(data.system);
    if (data.market_data) updateMarket(data.market_data);
    if (data.portfolio) updatePortfolio(data.portfolio);
    if (data.strategies) updateStrategies(data.strategies, data.strategy_signals, data.ensemble_signals);
    if (data.agent_activity) updateActivity(data.agent_activity);
    if (data.risk_summary) updateRisk(data.risk_summary);
    if (data.trades) updateTrades(data.trades);
    startCountdown();
}

// ── System Info ─────────────────────────────────────────────────────────────
function updateSystem(sys) {
    document.getElementById('iteration').textContent = sys.iteration;
    document.getElementById('uptime').textContent = sys.uptime_formatted;
    loopInterval = sys.loop_interval;

    const badge = document.getElementById('modeBadge');
    badge.textContent = sys.mode.toUpperCase();
    badge.className = `mode-badge ${sys.mode}`;
}

function startCountdown() {
    clearInterval(countdownTimer);
    let remaining = loopInterval;
    const el = document.getElementById('countdown');
    countdownTimer = setInterval(() => {
        remaining--;
        if (remaining <= 0) remaining = loopInterval;
        el.textContent = `${remaining}s`;
    }, 1000);
}

// ── Market Data ─────────────────────────────────────────────────────────────
function updateMarket(market) {
    const container = document.getElementById('priceCards');
    const symbols = Object.keys(market);

    if (!selectedSymbol && symbols.length > 0) selectedSymbol = symbols[0];

    container.innerHTML = symbols.map(symbol => {
        const d = market[symbol];
        const price = d.price || 0;
        const change = d.change_24h || 0;
        const changeClass = change >= 0 ? 'up' : 'down';
        const changeSign = change >= 0 ? '+' : '';
        const signal = d.signal || 'hold';

        // Store price history for sparkline
        if (!priceHistory[symbol]) priceHistory[symbol] = [];
        priceHistory[symbol].push(price);
        if (priceHistory[symbol].length > 30) priceHistory[symbol].shift();

        return `
            <div class="card price-card" onclick="selectSymbol('${symbol}')">
                <div class="price-symbol">${symbol.replace('USDT', '/USDT')}</div>
                <div class="price-value">$${formatNum(price)}</div>
                <div class="price-change ${changeClass}">${changeSign}${change.toFixed(2)}%</div>
                <div class="signal-badge ${signal}">${signal.toUpperCase()}</div>
                <div class="sparkline-container">
                    <canvas id="spark-${symbol}" width="200" height="40"></canvas>
                </div>
            </div>`;
    }).join('');

    // Draw sparklines
    symbols.forEach(symbol => {
        const canvas = document.getElementById(`spark-${symbol}`);
        if (canvas && priceHistory[symbol]) drawSparkline(canvas, priceHistory[symbol]);
    });

    // Update indicator tabs
    updateIndicatorTabs(symbols);
    if (selectedSymbol && market[selectedSymbol]) {
        updateIndicators(market[selectedSymbol].indicators || {});
    }
}

function selectSymbol(symbol) {
    selectedSymbol = symbol;
    // Re-trigger indicator update from last data
    const tabs = document.querySelectorAll('.indicator-tab');
    tabs.forEach(t => {
        t.classList.toggle('active', t.dataset.symbol === symbol);
    });
}

function updateIndicatorTabs(symbols) {
    const container = document.getElementById('indicatorTabs');
    container.innerHTML = symbols.map(s =>
        `<button class="indicator-tab ${s === selectedSymbol ? 'active' : ''}"
                 data-symbol="${s}" onclick="selectSymbol('${s}')">${s.replace('USDT', '')}</button>`
    ).join('');
}

function updateIndicators(indicators) {
    const grid = document.getElementById('indicatorGrid');
    if (!indicators || Object.keys(indicators).length === 0) {
        grid.innerHTML = '<div class="empty-state">Waiting for data...</div>';
        return;
    }

    const items = [
        { label: 'RSI', key: 'RSI', fmt: v => v.toFixed(1), color: v => v > 70 ? 'bearish' : v < 30 ? 'bullish' : 'neutral' },
        { label: 'MACD', key: 'MACD', fmt: v => v.toFixed(4), color: v => v > 0 ? 'bullish' : 'bearish' },
        { label: 'MACD Sig', key: 'MACD_signal', fmt: v => v.toFixed(4), color: () => 'neutral' },
        { label: 'MACD Hist', key: 'MACD_histogram', fmt: v => v.toFixed(4), color: v => v > 0 ? 'bullish' : 'bearish' },
        { label: 'EMA 9', key: 'EMA_9', fmt: v => '$' + formatNum(v), color: () => 'neutral' },
        { label: 'EMA 21', key: 'EMA_21', fmt: v => '$' + formatNum(v), color: () => 'neutral' },
        { label: 'EMA 50', key: 'EMA_50', fmt: v => '$' + formatNum(v), color: () => 'neutral' },
        { label: 'VWAP', key: 'VWAP', fmt: v => '$' + formatNum(v), color: () => 'neutral' },
        { label: 'BB Upper', key: 'BB_upper', fmt: v => '$' + formatNum(v), color: () => 'neutral' },
        { label: 'BB Lower', key: 'BB_lower', fmt: v => '$' + formatNum(v), color: () => 'neutral' },
        { label: 'BB %B', key: 'BB_pct', fmt: v => v.toFixed(2), color: v => v > 0.8 ? 'bearish' : v < 0.2 ? 'bullish' : 'neutral' },
        { label: 'ATR', key: 'ATR', fmt: v => v.toFixed(2), color: () => 'neutral' },
        { label: 'Stoch K', key: 'STOCH_K', fmt: v => v.toFixed(1), color: v => v > 80 ? 'bearish' : v < 20 ? 'bullish' : 'neutral' },
        { label: 'Stoch D', key: 'STOCH_D', fmt: v => v.toFixed(1), color: v => v > 80 ? 'bearish' : v < 20 ? 'bullish' : 'neutral' },
        { label: 'Volume', key: 'volume', fmt: v => formatCompact(v), color: () => 'neutral' },
    ];

    grid.innerHTML = items
        .filter(item => indicators[item.key] !== undefined && indicators[item.key] !== null)
        .map(item => {
            const v = indicators[item.key];
            return `<div class="indicator-item">
                <div class="indicator-label">${item.label}</div>
                <div class="indicator-value ${item.color(v)}">${item.fmt(v)}</div>
            </div>`;
        }).join('');
}

// ── Portfolio ───────────────────────────────────────────────────────────────
function updatePortfolio(port) {
    const totalValue = port.total_value || 0;
    const pnl = port.total_pnl || 0;
    const pnlPct = port.total_pnl_pct || 0;
    const pnlClass = pnl >= 0 ? 'positive' : 'negative';

    document.getElementById('totalValue').textContent = `$${formatNum(totalValue)}`;
    document.getElementById('cashBalance').textContent = `$${formatNum(port.cash_balance || 0)}`;

    const pnlEl = document.getElementById('totalPnl');
    pnlEl.textContent = `$${pnl >= 0 ? '+' : ''}${formatNum(pnl)} (${pnlPct >= 0 ? '+' : ''}${pnlPct.toFixed(2)}%)`;
    pnlEl.style.color = pnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)';

    document.getElementById('openPositions').textContent = `${port.open_positions || 0}/3`;

    const perf = port.performance || {};
    document.getElementById('totalTrades').textContent = perf.total_trades || 0;
    const wr = perf.win_rate;
    const wrEl = document.getElementById('winRate');
    wrEl.textContent = perf.total_trades > 0 ? `${wr.toFixed(1)}%` : '--';
    if (perf.total_trades > 0) wrEl.style.color = wr >= 50 ? 'var(--accent-green)' : 'var(--accent-red)';

    // Equity chart
    equityHistory.push(totalValue);
    if (equityHistory.length > 100) equityHistory.shift();
    drawEquityChart();
}

// ── Strategies ──────────────────────────────────────────────────────────────
function updateStrategies(strategies, signals, ensemble) {
    const container = document.getElementById('strategiesList');
    document.getElementById('strategyCount').textContent = `${strategies.length} strategies`;

    if (!strategies.length) {
        container.innerHTML = '<div class="empty-state"><div class="icon">🎯</div>No strategies loaded</div>';
        return;
    }

    container.innerHTML = strategies.map(s => {
        const scoreColor = s.score >= 70 ? 'var(--accent-green)' : s.score >= 40 ? 'var(--accent-yellow)' : 'var(--accent-red)';
        const stars = '★'.repeat(Math.round(s.score / 20)) + '☆'.repeat(5 - Math.round(s.score / 20));

        // Find signal for selected symbol
        let signalHtml = '';
        if (signals && selectedSymbol && signals[selectedSymbol] && signals[selectedSymbol][s.name]) {
            const sig = signals[selectedSymbol][s.name];
            signalHtml = `<div class="strategy-signal ${sig.action}">${sig.action.toUpperCase()}: ${sig.reason || 'No reason'}</div>`;
        }

        return `
            <div class="strategy-card" onclick="this.classList.toggle('expanded')">
                <div class="strategy-header">
                    <div>
                        <div class="strategy-name">${s.name}</div>
                        <div class="strategy-meta">
                            <span class="stars">${stars}</span>
                            <span>Trades: ${s.trade_count}</span>
                            <span>Win: ${s.win_rate.toFixed(0)}%</span>
                        </div>
                    </div>
                    <div class="strategy-score" style="color: ${scoreColor}">${s.score.toFixed(0)}</div>
                </div>
                ${signalHtml}
                <div class="strategy-methodology">${formatMethodology(s.methodology)}</div>
            </div>`;
    }).join('');
}

function formatMethodology(text) {
    if (!text) return '';
    return text
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n/g, '<br>');
}

// ── Agent Activity ──────────────────────────────────────────────────────────
function updateActivity(activities) {
    const feed = document.getElementById('activityFeed');
    document.getElementById('activityCount').textContent = `${activities.length} events`;

    if (!activities.length) {
        feed.innerHTML = '<div class="empty-state"><div class="icon">🤖</div>Waiting for activity...</div>';
        return;
    }

    feed.innerHTML = activities.slice(0, 50).map(a =>
        `<div class="activity-item">
            <span class="activity-time">${a.time}</span>
            <span class="activity-agent">${a.agent}</span>
            <span class="activity-text">${a.action}${a.details ? ' — ' + a.details : ''}</span>
        </div>`
    ).join('');
}

// ── Risk ────────────────────────────────────────────────────────────────────
function updateRisk(risk) {
    const dailyPnl = risk.daily_pnl || 0;
    const pnlEl = document.getElementById('dailyPnl');
    pnlEl.textContent = `$${dailyPnl >= 0 ? '+' : ''}${dailyPnl.toFixed(2)}`;
    pnlEl.style.color = dailyPnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)';

    document.getElementById('dailyLimit').textContent = `$${(risk.daily_loss_limit || 500).toFixed(2)}`;
    document.getElementById('riskPositions').textContent = `${risk.open_positions || 0}/${risk.max_positions || 3}`;

    const pct = risk.daily_loss_used_pct || 0;
    const bar = document.getElementById('riskBar');
    bar.style.width = `${Math.min(100, pct)}%`;
    bar.className = `risk-bar-fill ${pct > 70 ? 'high' : pct > 30 ? 'medium' : 'low'}`;
    document.getElementById('riskPct').textContent = `${pct.toFixed(1)}% used`;

    // Cooldowns
    const cooldowns = risk.cooldowns || {};
    const cdEl = document.getElementById('cooldowns');
    const active = Object.entries(cooldowns).filter(([, v]) => v > 0);
    if (active.length) {
        cdEl.innerHTML = active.map(([sym, secs]) =>
            `<div style="font-size:11px; color: var(--text-dim); margin-top:4px;">⏱ ${sym}: ${secs.toFixed(0)}s cooldown</div>`
        ).join('');
    } else {
        cdEl.innerHTML = '';
    }
}

// ── Trades ───────────────────────────────────────────────────────────────────
function updateTrades(trades) {
    const tbody = document.getElementById('tradesBody');
    if (!trades.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="empty-state">No trades yet — waiting for signals</td></tr>';
        return;
    }

    tbody.innerHTML = trades.slice(0, 30).map(t => {
        const pnl = t.pnl;
        let pnlHtml = '';
        if (pnl !== null && pnl !== undefined) {
            const cls = pnl >= 0 ? 'positive' : 'negative';
            pnlHtml = `<span class="${cls}">$${pnl >= 0 ? '+' : ''}${pnl.toFixed(2)}</span>`;
        }
        const sideClass = t.side === 'buy' ? 'positive' : 'negative';
        return `<tr>
            <td>${(t.created_at || '').slice(11, 19)}</td>
            <td>${t.symbol}</td>
            <td><span class="${sideClass}">${t.side.toUpperCase()}</span></td>
            <td>$${formatNum(t.price)}</td>
            <td>${pnlHtml}</td>
            <td style="color: var(--text-dim)">${t.strategy || ''}</td>
        </tr>`;
    }).join('');
}

// ── Charts ──────────────────────────────────────────────────────────────────
function drawSparkline(canvas, data) {
    if (!data || data.length < 2) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const min = Math.min(...data);
    const max = Math.max(...data);
    const range = max - min || 1;

    const isUp = data[data.length - 1] >= data[0];
    const color = isUp ? '#10b981' : '#ef4444';

    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;

    data.forEach((v, i) => {
        const x = (i / (data.length - 1)) * w;
        const y = h - ((v - min) / range) * (h - 4) - 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Fill gradient
    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    const gradient = ctx.createLinearGradient(0, 0, 0, h);
    gradient.addColorStop(0, isUp ? 'rgba(16,185,129,0.15)' : 'rgba(239,68,68,0.15)');
    gradient.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = gradient;
    ctx.fill();
}

function drawEquityChart() {
    const canvas = document.getElementById('equityChart');
    if (!canvas || equityHistory.length < 2) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width = canvas.offsetWidth;
    const h = canvas.height = canvas.offsetHeight;
    ctx.clearRect(0, 0, w, h);

    const data = equityHistory;
    const min = Math.min(...data) * 0.999;
    const max = Math.max(...data) * 1.001;
    const range = max - min || 1;

    const startVal = data[0];
    const endVal = data[data.length - 1];
    const isUp = endVal >= startVal;

    // Grid lines
    ctx.strokeStyle = 'rgba(99,102,241,0.08)';
    ctx.lineWidth = 0.5;
    for (let i = 0; i < 5; i++) {
        const y = (i / 4) * h;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
    }

    // Line
    ctx.beginPath();
    ctx.strokeStyle = isUp ? '#10b981' : '#ef4444';
    ctx.lineWidth = 2;
    data.forEach((v, i) => {
        const x = (i / (data.length - 1)) * w;
        const y = h - ((v - min) / range) * (h - 10) - 5;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Gradient fill
    const lastX = w;
    const lastY = h - ((endVal - min) / range) * (h - 10) - 5;
    ctx.lineTo(lastX, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    const gradient = ctx.createLinearGradient(0, 0, 0, h);
    gradient.addColorStop(0, isUp ? 'rgba(16,185,129,0.2)' : 'rgba(239,68,68,0.2)');
    gradient.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = gradient;
    ctx.fill();

    // Value label
    ctx.fillStyle = 'var(--text-dim)';
    ctx.font = '10px JetBrains Mono';
    ctx.fillText(`$${formatNum(endVal)}`, w - 80, 12);
}

// ── Utilities ───────────────────────────────────────────────────────────────
function formatNum(n) {
    if (n === undefined || n === null) return '0.00';
    if (n >= 1000) return n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    if (n >= 1) return n.toFixed(2);
    return n.toFixed(4);
}

function formatCompact(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(1) + 'B';
    if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
    return n.toFixed(0);
}

// ── Initialize ──────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    connectWS();

    // Fallback: poll if WebSocket fails
    setInterval(() => {
        if (!ws || ws.readyState !== WebSocket.OPEN) {
            fetch('/api/state')
                .then(r => r.json())
                .then(updateDashboard)
                .catch(() => {});
        }
    }, 10000);
});
