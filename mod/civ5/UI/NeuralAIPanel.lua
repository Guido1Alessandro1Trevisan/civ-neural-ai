-- UI/NeuralAIPanel.lua
-- In-game control panel, SP-only Quick AI Turns toggle, and spoiler-free 10D scout/intel table
-- for Civ5 Neural AI — 6-Brain v3-SimBa (Major 1.07M + Tactical + Diplomacy + Civics & Faith
-- + Smart City-States + Mayhem Barbarians).
-- Zero global hotkeys, zero base UI overrides, graceful stock-DLL fallback.

include("IconSupport");
include("InstanceManager");

local SAVE_KEY_ACTIVE           = "Civ5NeuralAI_Active";
local SAVE_KEY_TEMP             = "Civ5NeuralAI_Temp";
local SAVE_KEY_REVEAL_ALL       = "Civ5NeuralAI_RevealAll";
local SAVE_KEY_QUICK_AI_TURNS   = "Civ5NeuralAI_QuickAITurns";
local SAVE_KEY_USER_QUICK_MOVE  = "Civ5NeuralAI_UserQuickMove";
local SAVE_KEY_USER_QUICK_COMBAT = "Civ5NeuralAI_UserQuickCombat";

-- Mode constants matching CivNN::Mode in CivNeuralPolicyV3.h
local MODE_OFF    = 0;
local MODE_SAMPLE = 2;
local MODE_GREEDY = 3;

-- Exploration temperature presets
local TEMP_SHARP    = 0.0;
local TEMP_BALANCED = 0.25;
local TEMP_CREATIVE = 0.45;

-- GameOption keys for SP-only Quick AI Turns
local OPT_QUICK_MOVE   = (GameOptionTypes and GameOptionTypes.GAMEOPTION_QUICK_MOVEMENT) or "GAMEOPTION_QUICK_MOVEMENT";
local OPT_QUICK_COMBAT = (GameOptionTypes and GameOptionTypes.GAMEOPTION_QUICK_COMBAT)   or "GAMEOPTION_QUICK_COMBAT";

-- 10D personality focus axis names matching CivNN::ExtractLeaderBias10D order:
-- [1] aggression, [2] science, [3] naval, [4] wide_expansion, [5] diplomacy_gold,
-- [6] wonder_culture, [7] backstab_opportunism, [8] defensive_fortress,
-- [9] religion_faith, [10] city_state_patronage
-- Gracefully supports both 10D (v2/v3-SimBa) and legacy 6D native bindings.
local PERSONALITY_LABELS = {
    "Aggression",
    "Science",
    "Naval",
    "Expansion",
    "Diplomacy/Gold",
    "Culture/Wonders",
    "Opportunism",
    "Fortress",
    "Religion/Faith",
    "CS Patronage",
};

local g_SaveData = nil;
local g_bActive = true;
local g_fTemp = TEMP_BALANCED;
local g_bRevealAll = false;

-- SP-only Quick AI Turns state (strictly disabled in Multiplayer)
local g_bQuickAITurns = false;
local g_bSavedUserQuickMove = nil;
local g_bSavedUserQuickCombat = nil;
local g_bInAITurnQuickMode = false;

local g_IntelManager = InstanceManager:new("CivIntelRow", "RowRoot", Controls.IntelStack);

local function LogInfo(msg)
    print("[Civ5 Neural AI] " .. tostring(msg));
end

local function SafeWrap(label, fn)
    return function(...)
        local ok, res = pcall(fn, ...);
        if not ok then
            print("[Civ5 Neural AI] Error in " .. tostring(label) .. ": " .. tostring(res));
            return nil;
        end
        return res;
    end
end

-- ============================================================================
-- Native DLL Capability Detection
-- ============================================================================

local function HasNativeNeuralAI()
    return Game ~= nil and type(Game.IsNeuralAILoaded) == "function";
end

local function IsWeightsLoaded()
    if not HasNativeNeuralAI() then
        return false;
    end
    local ok, loaded = pcall(Game.IsNeuralAILoaded);
    return ok and (loaded == true);
end

local function IsMultiplayerGame()
    if Game == nil or type(Game.IsGameMultiPlayer) ~= "function" then
        return true;
    end
    local ok, isMP = pcall(Game.IsGameMultiPlayer);
    if not ok then
        return true;
    end
    return isMP == true;
end

-- ============================================================================
-- SaveData Persistence (Civ5NeuralAI_* keys)
-- ============================================================================

local function GetSaveData()
    if g_SaveData == nil and Modding ~= nil and type(Modding.OpenSaveData) == "function" then
        local ok, sd = pcall(Modding.OpenSaveData);
        if ok then
            g_SaveData = sd;
        end
    end
    return g_SaveData;
end

local function SnapTemperature(val)
    local t = tonumber(val);
    if t == nil then
        return TEMP_BALANCED;
    end
    if t <= 0.12 then
        return TEMP_SHARP;
    elseif t >= 0.35 then
        return TEMP_CREATIVE;
    else
        return TEMP_BALANCED;
    end
end

local function LoadSavedSettings()
    local sd = GetSaveData();
    if sd == nil then
        return;
    end

    local savedActive = sd.GetValue(SAVE_KEY_ACTIVE);
    if savedActive ~= nil then
        g_bActive = (tonumber(savedActive) ~= 0);
    else
        g_bActive = true;
    end

    local savedTemp = sd.GetValue(SAVE_KEY_TEMP);
    if savedTemp ~= nil then
        g_fTemp = SnapTemperature(savedTemp);
    else
        g_fTemp = TEMP_BALANCED;
    end

    local savedReveal = sd.GetValue(SAVE_KEY_REVEAL_ALL);
    if savedReveal ~= nil then
        g_bRevealAll = (tonumber(savedReveal) == 1);
    else
        g_bRevealAll = false;
    end

    local savedQuickAI = sd.GetValue(SAVE_KEY_QUICK_AI_TURNS);
    if savedQuickAI ~= nil then
        g_bQuickAITurns = (tonumber(savedQuickAI) == 1);
    else
        g_bQuickAITurns = false;
    end

    local savedUserMove = sd.GetValue(SAVE_KEY_USER_QUICK_MOVE);
    if savedUserMove ~= nil then
        g_bSavedUserQuickMove = (tonumber(savedUserMove) == 1);
    else
        g_bSavedUserQuickMove = nil;
    end

    local savedUserCombat = sd.GetValue(SAVE_KEY_USER_QUICK_COMBAT);
    if savedUserCombat ~= nil then
        g_bSavedUserQuickCombat = (tonumber(savedUserCombat) == 1);
    else
        g_bSavedUserQuickCombat = nil;
    end
end

local function PersistSettings()
    local sd = GetSaveData();
    if sd == nil then
        return;
    end
    sd.SetValue(SAVE_KEY_ACTIVE, g_bActive and 1 or 0);
    sd.SetValue(SAVE_KEY_TEMP, g_fTemp);
    sd.SetValue(SAVE_KEY_REVEAL_ALL, g_bRevealAll and 1 or 0);
    sd.SetValue(SAVE_KEY_QUICK_AI_TURNS, g_bQuickAITurns and 1 or 0);
    if g_bSavedUserQuickMove ~= nil then
        sd.SetValue(SAVE_KEY_USER_QUICK_MOVE, g_bSavedUserQuickMove and 1 or 0);
    end
    if g_bSavedUserQuickCombat ~= nil then
        sd.SetValue(SAVE_KEY_USER_QUICK_COMBAT, g_bSavedUserQuickCombat and 1 or 0);
    end
end

-- ============================================================================
-- SP-Only Quick AI Turns (Strict MP Gate + SaveData Prefs + Diffed SetOption)
-- ============================================================================

local function GetGameOptionBool(optKey)
    if Game == nil or type(Game.IsOption) ~= "function" then
        return nil;
    end
    local ok, val = pcall(Game.IsOption, optKey);
    if not ok then
        return nil;
    end
    return val == true;
end

local function SetGameOptionIfChanged(optKey, desiredBool)
    if Game == nil or Game.IsGameMultiPlayer() then
        return;
    end
    if type(Game.IsOption) ~= "function" or type(Game.SetOption) ~= "function" then
        return;
    end
    local cur = GetGameOptionBool(optKey);
    if cur ~= nil and cur ~= desiredBool then
        pcall(Game.SetOption, optKey, desiredBool);
    end
end

local function CaptureHumanQuickPrefs(bForce)
    if Game == nil or Game.IsGameMultiPlayer() then
        return;
    end
    if (not bForce) and g_bSavedUserQuickMove ~= nil and g_bSavedUserQuickCombat ~= nil then
        return;
    end
    local curMove = GetGameOptionBool(OPT_QUICK_MOVE);
    local curCombat = GetGameOptionBool(OPT_QUICK_COMBAT);
    if curMove ~= nil then
        g_bSavedUserQuickMove = curMove;
    end
    if curCombat ~= nil then
        g_bSavedUserQuickCombat = curCombat;
    end
    PersistSettings();
end

local function RestoreHumanQuickPrefs()
    if Game == nil or Game.IsGameMultiPlayer() then
        return;
    end
    if g_bSavedUserQuickMove ~= nil then
        SetGameOptionIfChanged(OPT_QUICK_MOVE, g_bSavedUserQuickMove);
    end
    if g_bSavedUserQuickCombat ~= nil then
        SetGameOptionIfChanged(OPT_QUICK_COMBAT, g_bSavedUserQuickCombat);
    end
    g_bInAITurnQuickMode = false;
end

local function EnableAITurnQuickMode()
    if Game == nil or Game.IsGameMultiPlayer() then
        return;
    end
    if not g_bQuickAITurns then
        return;
    end
    -- Snapshot human's latest in-game Quick Move / Quick Combat preferences before AI turns
    if not g_bInAITurnQuickMode then
        CaptureHumanQuickPrefs(true);
    end
    SetGameOptionIfChanged(OPT_QUICK_MOVE, true);
    SetGameOptionIfChanged(OPT_QUICK_COMBAT, true);
    g_bInAITurnQuickMode = true;
end

local function OnActivePlayerTurnEnd()
    if Game == nil or Game.IsGameMultiPlayer() then
        return;
    end
    if g_bQuickAITurns then
        EnableAITurnQuickMode();
    end
end

local function OnActivePlayerTurnStart()
    if Game == nil or Game.IsGameMultiPlayer() then
        return;
    end
    if g_bInAITurnQuickMode or g_bQuickAITurns then
        RestoreHumanQuickPrefs();
    end
end

local function ApplyToNativeDLL()
    if not HasNativeNeuralAI() then
        return;
    end

    if type(Game.SetNeuralAITemp) == "function" then
        pcall(Game.SetNeuralAITemp, g_fTemp);
    end

    if type(Game.SetNeuralAIMode) == "function" then
        if not g_bActive then
            pcall(Game.SetNeuralAIMode, MODE_OFF);
        elseif g_fTemp <= 0.001 then
            pcall(Game.SetNeuralAIMode, MODE_GREEDY);
        else
            pcall(Game.SetNeuralAIMode, MODE_SAMPLE);
        end
    end
end

-- ============================================================================
-- Spoiler-Free Scout / Intel Helpers
-- ============================================================================

local function GetMilitaryPosture(pActivePlayer, pTargetPlayer)
    local myMight = 1;
    local theirMight = 0;

    local okMe, valMe = pcall(function() return pActivePlayer:GetMilitaryMight(); end);
    if okMe and tonumber(valMe) ~= nil and valMe > 0 then
        myMight = valMe;
    end

    local okThem, valThem = pcall(function() return pTargetPlayer:GetMilitaryMight(); end);
    if okThem and tonumber(valThem) ~= nil then
        theirMight = valThem;
    end

    local ratio = theirMight / myMight;
    if ratio >= 1.75 then
        return "[COLOR_WARNING_TEXT]Overwhelming[ENDCOLOR]";
    elseif ratio >= 1.20 then
        return "[COLOR_YELLOW]Strong[ENDCOLOR]";
    elseif ratio >= 0.80 then
        return "Comparable";
    elseif ratio >= 0.45 then
        return "[COLOR_POSITIVE_TEXT]Weak[ENDCOLOR]";
    else
        return "[COLOR_POSITIVE_TEXT]Minimal[ENDCOLOR]";
    end
end

local function GetSciencePosture(pActivePlayer, pTargetPlayer)
    local myTeam = Teams[pActivePlayer:GetTeam()];
    local theirTeam = Teams[pTargetPlayer:GetTeam()];

    local myTechs = 0;
    local theirTechs = 0;
    if myTeam ~= nil and myTeam:GetTeamTechs() ~= nil then
        myTechs = myTeam:GetTeamTechs():GetNumTechsKnown() or 0;
    end
    if theirTeam ~= nil and theirTeam:GetTeamTechs() ~= nil then
        theirTechs = theirTeam:GetTeamTechs():GetNumTechsKnown() or 0;
    end

    local eraName = "";
    local eraID = pTargetPlayer:GetCurrentEra();
    if eraID ~= nil and GameInfo ~= nil and GameInfo.Eras ~= nil then
        local eraInfo = GameInfo.Eras[eraID];
        if eraInfo ~= nil then
            local key = eraInfo.ShortDescription or eraInfo.Description;
            if key ~= nil then
                eraName = Locale.ConvertTextKey(key);
            end
        end
    end

    local diff = theirTechs - myTechs;
    local relText = "Even";
    if diff >= 3 then
        relText = "[COLOR_WARNING_TEXT]Ahead[ENDCOLOR]";
    elseif diff <= -3 then
        relText = "[COLOR_POSITIVE_TEXT]Behind[ENDCOLOR]";
    end

    if eraName ~= "" then
        return relText .. " (" .. eraName .. ")";
    end
    return relText;
end

local function GetNavalPosture(iActiveTeam, pTargetPlayer, bRevealAll)
    local knownCities = 0;
    local coastalCities = 0;
    local sightedShips = 0;

    local okCities = pcall(function()
        for pCity in pTargetPlayer:Cities() do
            local pPlot = pCity:Plot();
            if pPlot ~= nil and (bRevealAll or pPlot:IsRevealed(iActiveTeam, false)) then
                knownCities = knownCities + 1;
                if pPlot:IsCoastalLand() then
                    coastalCities = coastalCities + 1;
                end
            end
        end
    end);

    local okUnits = pcall(function()
        local seaDomain = DomainTypes and DomainTypes.DOMAIN_SEA or nil;
        if seaDomain == nil then
            return;
        end
        for pUnit in pTargetPlayer:Units() do
            if pUnit:GetDomainType() == seaDomain and pUnit:IsCombatUnit() then
                local pPlot = pUnit:GetPlot();
                if pPlot ~= nil and (bRevealAll or pPlot:IsVisible(iActiveTeam, false)) then
                    sightedShips = sightedShips + 1;
                end
            end
        end
    end);

    if (not okCities) and (not okUnits) then
        return "Unknown";
    end

    if sightedShips >= 4 then
        return "[COLOR_CYAN]Maritime[ENDCOLOR]";
    elseif sightedShips >= 1 or coastalCities >= 2 then
        return "Coastal";
    elseif coastalCities == 1 then
        return "Light Coastal";
    elseif knownCities == 0 then
        return "[COLOR_GREY]Unscouted[ENDCOLOR]";
    else
        return "Landlocked";
    end
end

local function FormatPersonalityFocus(pTargetPlayer)
    if not HasNativeNeuralAI() then
        return "[COLOR_GREY]" .. Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_FOCUS_NA") .. "[ENDCOLOR]";
    end

    if type(pTargetPlayer.IsNeuralAIActive) == "function" then
        local okAct, isAct = pcall(function() return pTargetPlayer:IsNeuralAIActive(); end);
        if okAct and isAct == false then
            return "[COLOR_GREY]" .. Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_FOCUS_INACTIVE") .. "[ENDCOLOR]";
        end
    end

    if type(pTargetPlayer.GetNeuralPersonality) ~= "function" then
        return "[COLOR_GREY]" .. Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_FOCUS_NA") .. "[ENDCOLOR]";
    end

    local ok, z1, z2, z3, z4, z5, z6, z7, z8, z9, z10 = pcall(function()
        return pTargetPlayer:GetNeuralPersonality();
    end);
    if not ok or type(z1) ~= "number" then
        return "[COLOR_GREY]" .. Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_FOCUS_NA") .. "[ENDCOLOR]";
    end

    local rawVals = { z1, z2, z3, z4, z5, z6, z7, z8, z9, z10 };
    local scores = {};
    local dims = 0;
    for i = 1, 10 do
        if type(rawVals[i]) == "number" then
            dims = dims + 1;
            table.insert(scores, { idx = i, val = rawVals[i] });
        end
    end
    if #scores == 0 then
        return "[COLOR_GREY]" .. Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_FOCUS_NA") .. "[ENDCOLOR]";
    end

    table.sort(scores, function(a, b) return a.val > b.val; end);

    local top1 = scores[1];
    local top2 = scores[2];
    local pct1 = math.floor((top1.val * 100) + 0.5);
    local label1 = PERSONALITY_LABELS[top1.idx] or "Balanced";

    if top2 ~= nil then
        local pct2 = math.floor((top2.val * 100) + 0.5);
        local label2 = PERSONALITY_LABELS[top2.idx] or "Balanced";
        local secondThreshold = (dims >= 10) and 14 or 18;
        if pct2 >= secondThreshold then
            return string.format("%s %d%% / %s %d%%", label1, pct1, label2, pct2);
        end
    end
    return string.format("%s %d%%", label1, pct1);
end

-- ============================================================================
-- UI Rendering
-- ============================================================================

local function UpdateStatusBanner()
    if HasNativeNeuralAI() then
        if IsWeightsLoaded() then
            if g_bActive then
                Controls.StatusLabel:SetText(Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_STATUS_ACTIVE"));
            else
                Controls.StatusLabel:SetText(Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_STATUS_PAUSED"));
            end
        else
            Controls.StatusLabel:SetText(Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_STATUS_NO_WEIGHTS"));
        end
    else
        Controls.StatusLabel:SetText(Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_STATUS_STOCK"));
    end
end

local function UpdateControlStates()
    if g_bActive then
        Controls.ActiveToggleLabel:SetText(Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_TOGGLE_ON"));
    else
        Controls.ActiveToggleLabel:SetText(Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_TOGGLE_OFF"));
    end

    Controls.TempSharpSelected:SetHide(g_fTemp > 0.12);
    Controls.TempBalancedSelected:SetHide(g_fTemp <= 0.12 or g_fTemp >= 0.35);
    Controls.TempCreativeSelected:SetHide(g_fTemp < 0.35);

    if Controls.QuickAITurnsCheckBox ~= nil then
        if IsMultiplayerGame() then
            Controls.QuickAITurnsCheckBox:SetCheck(false);
            Controls.QuickAITurnsCheckBox:SetDisabled(true);
            Controls.QuickAITurnsCheckBox:SetToolTipString(Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_QUICK_AI_MP_TT"));
        else
            Controls.QuickAITurnsCheckBox:SetDisabled(false);
            Controls.QuickAITurnsCheckBox:SetCheck(g_bQuickAITurns);
            Controls.QuickAITurnsCheckBox:SetToolTipString(Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_QUICK_AI_TT"));
        end
    end

    Controls.ObserverCheckBox:SetCheck(g_bRevealAll);
end

local function PopulateIntelTable()
    g_IntelManager:ResetInstances();

    local iActivePlayer = Game.GetActivePlayer();
    local pActivePlayer = Players[iActivePlayer];
    if pActivePlayer == nil then
        Controls.EmptyIntelLabel:SetHide(false);
        return;
    end

    local iActiveTeam = pActivePlayer:GetTeam();
    local pActiveTeam = Teams[iActiveTeam];
    local maxMajor = (GameDefines and GameDefines.MAX_MAJOR_CIVS) or 22;

    local shownCount = 0;
    for iPlayer = 0, maxMajor - 1 do
        local pPlayer = Players[iPlayer];
        if pPlayer ~= nil
            and iPlayer ~= iActivePlayer
            and pPlayer:IsAlive()
            and (not pPlayer:IsMinorCiv())
            and (not pPlayer:IsBarbarian()) then

            local iTeam = pPlayer:GetTeam();
            local bHasMet = (pActiveTeam ~= nil) and pActiveTeam:IsHasMet(iTeam);

            if bHasMet or g_bRevealAll then
                shownCount = shownCount + 1;
                local row = g_IntelManager:GetInstance();

                CivIconHookup(iPlayer, 32, row.RowCivIcon, row.RowCivIconBG, row.RowCivIconShadow, false, true);

                local civName = pPlayer:GetCivilizationShortDescription();
                if civName == nil or civName == "" then
                    civName = "Player " .. tostring(iPlayer);
                end

                local bAtWar = (pActiveTeam ~= nil) and pActiveTeam:IsAtWar(iTeam);
                if bAtWar then
                    civName = civName .. " [COLOR_WARNING_TEXT](War)[ENDCOLOR]";
                elseif not bHasMet then
                    civName = civName .. " [COLOR_GREY](Unmet)[ENDCOLOR]";
                end

                row.CivNameLabel:SetText(civName);
                row.MilitaryLabel:SetText(GetMilitaryPosture(pActivePlayer, pPlayer));
                row.ScienceLabel:SetText(GetSciencePosture(pActivePlayer, pPlayer));
                row.NavalLabel:SetText(GetNavalPosture(iActiveTeam, pPlayer, g_bRevealAll));
                row.FocusLabel:SetText(FormatPersonalityFocus(pPlayer));
            end
        end
    end

    Controls.EmptyIntelLabel:SetHide(shownCount > 0);
    Controls.IntelStack:CalculateSize();
    Controls.IntelStack:ReprocessAnchoring();
    Controls.IntelScrollPanel:CalculateInternalSize();
end

local function RefreshUI()
    local iActivePlayer = Game.GetActivePlayer();
    if iActivePlayer ~= nil and iActivePlayer >= 0 then
        CivIconHookup(iActivePlayer, 64, Controls.CivIcon, Controls.CivIconBG, Controls.CivIconShadow, false, true);
    end
    UpdateStatusBanner();
    UpdateControlStates();
    PopulateIntelTable();
end

-- ============================================================================
-- Control Callbacks
-- ============================================================================

local function OnActiveToggle()
    g_bActive = not g_bActive;
    PersistSettings();
    ApplyToNativeDLL();
    RefreshUI();
end
Controls.ActiveToggleButton:RegisterCallback(Mouse.eLClick, SafeWrap("OnActiveToggle", OnActiveToggle));

local function SetTemperaturePreset(tempVal)
    g_fTemp = SnapTemperature(tempVal);
    PersistSettings();
    ApplyToNativeDLL();
    RefreshUI();
end

Controls.TempSharpButton:RegisterCallback(Mouse.eLClick, SafeWrap("TempSharp", function()
    SetTemperaturePreset(TEMP_SHARP);
end));

Controls.TempBalancedButton:RegisterCallback(Mouse.eLClick, SafeWrap("TempBalanced", function()
    SetTemperaturePreset(TEMP_BALANCED);
end));

Controls.TempCreativeButton:RegisterCallback(Mouse.eLClick, SafeWrap("TempCreative", function()
    SetTemperaturePreset(TEMP_CREATIVE);
end));

local function OnQuickAITurnsToggle(bIsChecked)
    if Game == nil or Game.IsGameMultiPlayer() then
        g_bQuickAITurns = false;
        UpdateControlStates();
        return;
    end
    g_bQuickAITurns = (bIsChecked == true);
    if g_bQuickAITurns then
        CaptureHumanQuickPrefs(true);
    else
        RestoreHumanQuickPrefs();
    end
    PersistSettings();
    UpdateControlStates();
end
if Controls.QuickAITurnsCheckBox ~= nil then
    Controls.QuickAITurnsCheckBox:RegisterCheckHandler(SafeWrap("OnQuickAITurnsToggle", OnQuickAITurnsToggle));
end

local function OnObserverToggle(bIsChecked)
    g_bRevealAll = (bIsChecked == true);
    PersistSettings();
    PopulateIntelTable();
end
Controls.ObserverCheckBox:RegisterCheckHandler(SafeWrap("OnObserverToggle", OnObserverToggle));

local function OnClose()
    ContextPtr:SetHide(true);
end
Controls.CloseButton:RegisterCallback(Mouse.eLClick, SafeWrap("OnClose", OnClose));
Controls.RefreshButton:RegisterCallback(Mouse.eLClick, SafeWrap("OnRefresh", RefreshUI));

-- ============================================================================
-- Context Lifecycle & Additional Information Dropdown Registration
-- ============================================================================

local function ShowHideHandler(bIsHide, bInitState)
    if not bIsHide then
        RefreshUI();
    end
end
ContextPtr:SetShowHideHandler(SafeWrap("ShowHideHandler", ShowHideHandler));

-- Only handle ESC while the panel is visible (zero global hotkeys).
local function InputHandler(uiMsg, wParam, lParam)
    if ContextPtr:IsHidden() then
        return false;
    end
    if uiMsg == KeyEvents.KeyDown and wParam == Keys.VK_ESCAPE then
        OnClose();
        return true;
    end
    return false;
end
ContextPtr:SetInputHandler(SafeWrap("InputHandler", InputHandler));

local function OnOpenPanel()
    ContextPtr:SetHide(false);
end

local function OnAdditionalInformationDropdownGatherEntries(additionalEntries)
    table.insert(additionalEntries, {
        text = Locale.ConvertTextKey("TXT_KEY_NEURAL_AI_MENU"),
        call = SafeWrap("OnOpenPanel", OnOpenPanel),
    });
end

local function OnLoadScreenClose()
    LoadSavedSettings();
    ApplyToNativeDLL();
    if Game ~= nil and (not Game.IsGameMultiPlayer()) then
        if g_bSavedUserQuickMove ~= nil or g_bSavedUserQuickCombat ~= nil then
            RestoreHumanQuickPrefs();
        end
    end
end

ContextPtr:SetHide(true);

LoadSavedSettings();
ApplyToNativeDLL();

Events.LoadScreenClose.Add(SafeWrap("OnLoadScreenClose", OnLoadScreenClose));
Events.GameplaySetActivePlayer.Add(SafeWrap("OnActivePlayerChanged", OnClose));
if Events.ActivePlayerTurnEnd ~= nil then
    Events.ActivePlayerTurnEnd.Add(SafeWrap("OnActivePlayerTurnEnd", OnActivePlayerTurnEnd));
end
if Events.ActivePlayerTurnStart ~= nil then
    Events.ActivePlayerTurnStart.Add(SafeWrap("OnActivePlayerTurnStart", OnActivePlayerTurnStart));
end

LuaEvents.AdditionalInformationDropdownGatherEntries.Add(
    SafeWrap("AdditionalInformationDropdownGatherEntries", OnAdditionalInformationDropdownGatherEntries)
);
LuaEvents.RequestRefreshAdditionalInformationDropdownEntries();

LogInfo("Loaded UI/NeuralAIPanel.lua — 6-Brain v3-SimBa (native DLL: " .. tostring(HasNativeNeuralAI()) .. ")");
