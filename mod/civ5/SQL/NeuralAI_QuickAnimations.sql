-- SQL/NeuralAI_QuickAnimations.sql
-- Speeds up Civilization V UI animations cleanly in both Singleplayer and Multiplayer.
-- Client-side UI define only: zero gameplay, rules, or multiplayer sync impact.

UPDATE CustomModOptions SET Value = 1 WHERE Name = 'UI_QUICK_ANIMATIONS';
