"""
Adaptive MPC prototype for Water-Energy Nexus optimization.
Simulates a water tank + pump under dynamic electricity prices and solar availability.
"""
import numpy as np

def generate_prices_and_res(n_steps=96):
    """Generate 15-min dynamic electricity prices and solar RES profile."""
    t = np.arange(n_steps)
    # Dynamic price: cheap at night, expensive in evening peak
    price = 0.10 + 0.08 * np.sin(2 * np.pi * (t - 30) / 96) + 0.05 * (t > 65) * (t < 80)
    # Solar RES profile (0 at night, peak midday)
    solar = np.maximum(0, np.sin(np.pi * (t - 24) / 48)) * 5.0
    return price, solar

def simulate_mpc(n_steps=96, horizon=8):
    price, solar = generate_prices_and_res(n_steps)
    tank = 50.0  # m3 initial
    tank_min, tank_max = 20.0, 100.0
    demand = 0.8  # m3 per step
    pump_max = 2.0
    cost_total = 0.0

    for t in range(n_steps - horizon):
        # Simple receding-horizon lookahead: pump if next window price is high
        future_prices = price[t:t+horizon]
        future_solar = solar[t:t+horizon]
        net_cost = future_prices - 0.02 * future_solar
        should_pump = net_cost.mean() < price[t] or tank < 40.0

        pump = min(pump_max, max(0.0, (tank_max - tank) / horizon)) if should_pump else 0.0
        tank = np.clip(tank + pump - demand, tank_min, tank_max)
        cost_total += pump * price[t] * (1.0 - 0.1 * (solar[t] > 1.0))

    return cost_total, tank

if __name__ == "__main__":
    cost, final_tank = simulate_mpc()
    print(f"Total pumping cost: {cost:.2f} | Final tank level: {final_tank:.2f} m3")
