# Reinforcement Learning — Algorithm Notebooks

One Jupyter notebook per reinforcement learning algorithm, each
applied to a different real-world domain. Every notebook needs
only Python 3 and NumPy (`pip install numpy`); open it in Jupyter
or Google Colab and run all cells in order.

| Algorithm | Application domain | Notebook |
|---|---|---|
| Multi-Armed Bandits | Healthcare — adaptive clinical trial | `bandits_clinical_trial.ipynb` |
| Dynamic Programming | Energy — home battery dispatch | `dynamic_programming_battery.ipynb` |
| Monte Carlo Methods | Logistics — warehouse picking robot | `monte_carlo_warehouse.ipynb` |
| SARSA | Transport — adaptive traffic signal | `sarsa_traffic_signal.ipynb` |
| Q-Learning | Autonomous vehicles — delivery route choice | `q_learning_delivery_route.ipynb` |
| Deep Q-Network (DQN) | Energy — data-centre cooling | `dqn_data_centre_cooling.ipynb` |
| REINFORCE | Healthcare — stroke rehabilitation programme | `reinforce_rehabilitation.ipynb` |
| Actor–Critic | Autonomous vehicles — lane keeping | `actor_critic_lane_keeping.ipynb` |
| TRPO | Robotics — quadruped locomotion | `trpo_quadruped.ipynb` |
| PPO | Language models — RLHF fine-tuning | `ppo_rlhf_finetuning.ipynb` |
| DDPG | Robotics — robotic arm reaching | `ddpg_robot_arm.ipynb` |
| TD3 | Autonomous vehicles — automated parking | `td3_automated_parking.ipynb` |
| Soft Actor–Critic (SAC) | Robotics — connector insertion | `sac_connector_insertion.ipynb` |
| Model-Based RL | Autonomous vehicles — motion planning | `model_based_motion_planning.ipynb` |
| Imitation & Inverse RL | Autonomous vehicles — learning from human driving | `imitation_dagger_driving.ipynb` |
| Offline RL | Healthcare — ICU treatment records (synthetic) | `offline_rl_icu_records.ipynb` |
| Multi-Agent RL | Transport — city traffic signal network | `multi_agent_traffic_network.ipynb` |
| RL from Human Preferences | Language models — assistant alignment | `preference_learning_dpo.ipynb` |

Each program trains in a simulator or on synthetic data with invented parameters, to make the algorithm concrete. A real system in these domains adds validated models, safety constraints outside the learned policy, and human oversight.
