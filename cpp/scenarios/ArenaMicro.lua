------------------------------------------------------------------------------
--  FILE:    ArenaMicro.lua
--  PURPOSE: Configurable L1-L5 Curriculum Arena Map Script for CivRL
--           (Real Civ 5: Brave New World / civ5-headless engine; zero equal.db edits).
--
--  Environment Variables:
--    CIV5_ARENA_LEVEL   = L1 | L2 | L3 | L4 | L5  (also accepts 1..5)
--                         L1 =  8x8  (wrapX=0)  Pure tactical combat
--                         L2 = 12x12 (wrapX=0)  City micro + combat + settlers/workers
--                         L3 = 16x16 (wrapX=0)  Compact 4-civ empire + tech/policy/trade
--                         L4 = 24x24 (wrapX=0)  Full-subsystem fast macro arena
--                         L5 = 66x42 (wrapX=1)  Full standard BNW 6-civ game
--    CIV5_ARENA_W       = explicit map width override  (integer, 6..128)
--    CIV5_ARENA_H       = explicit map height override (integer, 6..80)
--    CIV5_ARENA_WRAP_X  = 0 or 1 override for cylindrical X wrapping
------------------------------------------------------------------------------

if include then
	include("MapGenerator");
end

------------------------------------------------------------------------------
-- Configuration & Environment Parsing (Lua 5.1 safe)
------------------------------------------------------------------------------

local ARENA_LEVEL_PRESETS = {
	L1 = { w = 8,  h = 8,  wrapX = false, level = 1 },
	L2 = { w = 12, h = 12, wrapX = false, level = 2 },
	L3 = { w = 16, h = 16, wrapX = false, level = 3 },
	L4 = { w = 24, h = 24, wrapX = false, level = 4 },
	L5 = { w = 66, h = 42, wrapX = true,  level = 5 },
};

local function SafeGetEnv(name)
	if os and os.getenv then
		local v = os.getenv(name);
		if v ~= nil and v ~= "" then
			return v;
		end
	end
	return nil;
end

local function ClampInt(v, lo, hi)
	v = math.floor(v);
	if v < lo then return lo; end
	if v > hi then return hi; end
	return v;
end

local function ResolveArenaConfig(worldSize)
	local preset = ARENA_LEVEL_PRESETS.L2;

	local rawLevel = SafeGetEnv("CIV5_ARENA_LEVEL");
	if rawLevel then
		local key = string.upper(rawLevel);
		if key == "1" then key = "L1";
		elseif key == "2" then key = "L2";
		elseif key == "3" then key = "L3";
		elseif key == "4" then key = "L4";
		elseif key == "5" then key = "L5";
		end
		if ARENA_LEVEL_PRESETS[key] then
			preset = ARENA_LEVEL_PRESETS[key];
		end
	elseif worldSize ~= nil and GameInfo and GameInfo.Worlds then
		local wSmall = GameInfo.Worlds.WORLDSIZE_SMALL and GameInfo.Worlds.WORLDSIZE_SMALL.ID or -1;
		local wTiny  = GameInfo.Worlds.WORLDSIZE_TINY  and GameInfo.Worlds.WORLDSIZE_TINY.ID  or -1;
		local wStd   = GameInfo.Worlds.WORLDSIZE_STANDARD and GameInfo.Worlds.WORLDSIZE_STANDARD.ID or -1;
		if worldSize == wSmall or worldSize == wStd then
			preset = ARENA_LEVEL_PRESETS.L5;
		elseif worldSize == wTiny then
			preset = ARENA_LEVEL_PRESETS.L3;
		else
			preset = ARENA_LEVEL_PRESETS.L2;
		end
	end

	local w = preset.w;
	local h = preset.h;
	local wrapX = preset.wrapX;

	local envW = tonumber(SafeGetEnv("CIV5_ARENA_W"));
	if envW and envW > 0 then
		w = ClampInt(envW, 6, 128);
	end
	local envH = tonumber(SafeGetEnv("CIV5_ARENA_H"));
	if envH and envH > 0 then
		h = ClampInt(envH, 6, 80);
	end
	local envWrap = SafeGetEnv("CIV5_ARENA_WRAP_X");
	if envWrap then
		local lw = string.lower(envWrap);
		wrapX = (lw == "1" or lw == "true" or lw == "yes");
	end

	return {
		w = w,
		h = h,
		wrapX = wrapX,
		level = preset.level,
	};
end

local g_ArenaCfg = nil;
local g_MajorStarts = {};

------------------------------------------------------------------------------
-- Civ 5 Map Script Metadata & Initialization Hooks
------------------------------------------------------------------------------

function GetMapScriptInfo()
	return {
		Name = "CivRL Arena Micro (L1-L5)",
		Description = "Configurable hex arena for L1-L5 CivRL curriculum and full-game evaluation.",
		IconAtlas = "WORLDTYPE_ATLAS_2",
		IconIndex = 0,
		DefaultCityStates = 0,
		SupportsSinglePlayer = true,
		SupportsMultiplayer = false,
	};
end

function GetMapInitData(worldSize)
	g_ArenaCfg = ResolveArenaConfig(worldSize);
	return {
		Width = g_ArenaCfg.w,
		Height = g_ArenaCfg.h,
		WrapX = g_ArenaCfg.wrapX,
		WrapY = false,
		TopLatitude = 70,
		BottomLatitude = -70,
	};
end

------------------------------------------------------------------------------
-- Helpers: Safe DB Lookups & Geometry
------------------------------------------------------------------------------

local function GetTerrainID(typeName, fallback)
	if GameInfo and GameInfo.Terrains and GameInfo.Terrains[typeName] then
		return GameInfo.Terrains[typeName].ID;
	end
	return fallback;
end

local function GetFeatureID(typeName, fallback)
	if GameInfo and GameInfo.Features and GameInfo.Features[typeName] then
		return GameInfo.Features[typeName].ID;
	end
	return fallback;
end

local function GetImprovementID(typeName)
	if GameInfo and GameInfo.Improvements and GameInfo.Improvements[typeName] then
		return GameInfo.Improvements[typeName].ID;
	end
	return -1;
end

local function IsNearAnyStart(x, y, minDist)
	for _, s in ipairs(g_MajorStarts) do
		if Map.PlotDistance(x, y, s.x, s.y) <= minDist then
			return true;
		end
	end
	return false;
end

------------------------------------------------------------------------------
-- 1. Plot Types (Land, Hills, Occasional Peaks, Optional L5 Coast Rim)
------------------------------------------------------------------------------

function GeneratePlotTypes()
	local iW, iH = Map.GetGridSize();
	local isLarge = (iW >= 40 and iH >= 24);
	local allowMountains = (iW >= 16 and iH >= 16);

	for y = 0, iH - 1 do
		for x = 0, iW - 1 do
			local plot = Map.GetPlot(x, y);
			if plot then
				local ptype = PlotTypes.PLOT_LAND;

				-- On L5 (66x42), add a 2-tile coastal ocean border around a rich central pangaea
				-- so naval/coastal mechanics are genuinely exercised.
				local isOceanRim = false;
				if isLarge then
					local edgeY = (y <= 1 or y >= iH - 2);
					local edgeX = (not Map.IsWrapX()) and (x <= 1 or x >= iW - 2);
					local cornerCut = (y == 2 or y == iH - 3) and (Map.Rand(100, "ArenaCoast") < 45);
					if edgeY or edgeX or cornerCut then
						isOceanRim = true;
					end
				end

				if isOceanRim then
					ptype = PlotTypes.PLOT_OCEAN;
				else
					local r = Map.Rand(100, "ArenaPlotType");
					local onOuterEdge = (x == 0 or x == iW - 1 or y == 0 or y == iH - 1);
					if allowMountains and (not onOuterEdge) and r < 4 then
						ptype = PlotTypes.PLOT_MOUNTAIN;
					elseif r < 26 then
						ptype = PlotTypes.PLOT_HILLS;
					else
						ptype = PlotTypes.PLOT_LAND;
					end
				end

				plot:SetPlotType(ptype, false, false);
			end
		end
	end

	Map.RecalculateAreas();
end

------------------------------------------------------------------------------
-- 2. Terrain Types (Balanced Grassland & Plains + Light Biome Variety on L4/L5)
------------------------------------------------------------------------------

function GenerateTerrain()
	local iW, iH = Map.GetGridSize();
	local tGrass  = GetTerrainID("TERRAIN_GRASS",  TerrainTypes.TERRAIN_GRASS);
	local tPlains = GetTerrainID("TERRAIN_PLAINS", TerrainTypes.TERRAIN_PLAINS);
	local tDesert = GetTerrainID("TERRAIN_DESERT", TerrainTypes.TERRAIN_DESERT);
	local tTundra = GetTerrainID("TERRAIN_TUNDRA", TerrainTypes.TERRAIN_TUNDRA);
	local tCoast  = GetTerrainID("TERRAIN_COAST",  TerrainTypes.TERRAIN_COAST);
	local tOcean  = GetTerrainID("TERRAIN_OCEAN",  TerrainTypes.TERRAIN_OCEAN);

	local allowBiome = (iW >= 24 and iH >= 24);

	for y = 0, iH - 1 do
		local latFrac = math.abs((y + 0.5) / iH - 0.5) * 2.0; -- 0 at equator, 1 at poles
		for x = 0, iW - 1 do
			local plot = Map.GetPlot(x, y);
			if plot then
				local pt = plot:GetPlotType();
				if pt == PlotTypes.PLOT_OCEAN then
					-- Coastal shelf adjacent to land, deep ocean elsewhere
					local adjLand = false;
					for dy = -1, 1 do
						for dx = -1, 1 do
							local nx = x + dx;
							local ny = y + dy;
							if ny >= 0 and ny < iH then
								if Map.IsWrapX() then
									nx = (nx + iW) % iW;
								end
								if nx >= 0 and nx < iW then
									local np = Map.GetPlot(nx, ny);
									if np and np:GetPlotType() ~= PlotTypes.PLOT_OCEAN then
										adjLand = true;
									end
								end
							end
						end
					end
					plot:SetTerrainType(adjLand and tCoast or tOcean, false, false);
				else
					local r = Map.Rand(100, "ArenaTerrain");
					local chosen = tGrass;
					if allowBiome and latFrac > 0.80 and r < 45 then
						chosen = tTundra;
					elseif allowBiome and latFrac < 0.22 and r < 14 then
						chosen = tDesert;
					elseif r < 56 then
						chosen = tGrass;
					else
						chosen = tPlains;
					end
					plot:SetTerrainType(chosen, false, false);
				end
			end
		end
	end
end

------------------------------------------------------------------------------
-- 3. Rivers (Tactical Crossing Modifiers + Fresh Water Yields)
------------------------------------------------------------------------------

function AddRivers()
	local iW, iH = Map.GetGridSize();
	if iW < 6 or iH < 6 then return; end

	local numRivers = 1;
	if iW >= 40 then numRivers = 5;
	elseif iW >= 24 then numRivers = 3;
	elseif iW >= 12 then numRivers = 2;
	end

	local flowS  = FlowDirectionTypes and FlowDirectionTypes.FLOWDIRECTION_SOUTH or 1;
	local flowSE = FlowDirectionTypes and FlowDirectionTypes.FLOWDIRECTION_SOUTHEAST or 2;

	for rIdx = 1, numRivers do
		local x = math.floor((iW * rIdx) / (numRivers + 1));
		local jitter = Map.Rand(3, "ArenaRiverX") - 1;
		x = ClampInt(x + jitter, 1, iW - 2);

		local yStart = ClampInt(1 + Map.Rand(math.max(1, math.floor(iH / 4)), "ArenaRiverY"), 1, iH - 2);
		local yEnd   = ClampInt(iH - 2, yStart, iH - 2);

		for y = yStart, yEnd do
			local plot = Map.GetPlot(x, y);
			if plot and plot:GetPlotType() ~= PlotTypes.PLOT_OCEAN then
				plot:SetWOfRiver(true, flowS);
				if (y + rIdx) % 3 == 0 and x + 1 < iW - 1 then
					plot:SetNEOfRiver(true, flowSE);
				end
			end
		end
	end
end

------------------------------------------------------------------------------
-- 4. Lakes (Optional Small Fresh-Water Lakes on L4/L5 Only)
------------------------------------------------------------------------------

function AddLakes()
	local iW, iH = Map.GetGridSize();
	if iW < 24 or iH < 24 then return; end
	-- Small single-tile inland lake near map center for fresh water diversity
	local cx = ClampInt(math.floor(iW / 2) + Map.Rand(5, "ArenaLakeX") - 2, 3, iW - 4);
	local cy = ClampInt(math.floor(iH / 2) + Map.Rand(5, "ArenaLakeY") - 2, 3, iH - 4);
	local p = Map.GetPlot(cx, cy);
	if p and p:GetPlotType() ~= PlotTypes.PLOT_OCEAN then
		p:SetPlotType(PlotTypes.PLOT_OCEAN, false, false);
		p:SetTerrainType(GetTerrainID("TERRAIN_COAST", TerrainTypes.TERRAIN_COAST), false, false);
	end
	Map.RecalculateAreas();
end

------------------------------------------------------------------------------
-- 5. Features (Forests & Light Jungle for Tactical Cover & Production)
------------------------------------------------------------------------------

function AddFeatures()
	local iW, iH = Map.GetGridSize();
	local fForest = GetFeatureID("FEATURE_FOREST", -1);
	local fJungle = GetFeatureID("FEATURE_JUNGLE", -1);
	local tDesert = GetTerrainID("TERRAIN_DESERT", -1);
	local allowJungle = (iW >= 16 and iH >= 16 and fJungle >= 0);

	for y = 0, iH - 1 do
		local latFrac = math.abs((y + 0.5) / iH - 0.5) * 2.0;
		for x = 0, iW - 1 do
			local plot = Map.GetPlot(x, y);
			if plot then
				local pt = plot:GetPlotType();
				local tt = plot:GetTerrainType();
				if (pt == PlotTypes.PLOT_LAND or pt == PlotTypes.PLOT_HILLS) and tt ~= tDesert then
					local r = Map.Rand(100, "ArenaFeature");
					if allowJungle and latFrac < 0.25 and pt == PlotTypes.PLOT_LAND and r < 10 then
						plot:SetFeatureType(fJungle);
					elseif fForest >= 0 and r < 20 then
						plot:SetFeatureType(fForest);
					end
				end
			end
		end
	end
end

------------------------------------------------------------------------------
-- 6. Goody Huts (Skipped on L1 Pure Combat; Balanced on L2-L5)
------------------------------------------------------------------------------

function AddGoodies()
	local iW, iH = Map.GetGridSize();
	if iW <= 8 and iH <= 8 then
		return;
	end
	local goodyID = GetImprovementID("IMPROVEMENT_GOODY_HUT");
	if goodyID < 0 then
		return;
	end

	local targetCount = ClampInt(math.floor((iW * iH) / 60), 2, 16);
	local placed = 0;
	local attempts = 0;
	while placed < targetCount and attempts < targetCount * 20 do
		attempts = attempts + 1;
		local x = Map.Rand(iW, "ArenaGoodyX");
		local y = Map.Rand(iH, "ArenaGoodyY");
		local p = Map.GetPlot(x, y);
		if p and (p:GetPlotType() == PlotTypes.PLOT_LAND or p:GetPlotType() == PlotTypes.PLOT_HILLS) then
			if p:GetImprovementType() == -1 and not IsNearAnyStart(x, y, 2) then
				p:SetImprovementType(goodyID);
				placed = placed + 1;
			end
		end
	end
end

------------------------------------------------------------------------------
-- 7. Balanced Starting Plots & Dynamic Resource Distribution
------------------------------------------------------------------------------

local function CollectResourcePools()
	local bonusLand = {};
	local strategicLand = {};
	local luxuryLand = {};

	if not (GameInfo and GameInfo.Resources) then
		return bonusLand, strategicLand, luxuryLand;
	end

	-- Exclude sea-only and special city-state/great-person resources
	local skipTypes = {
		RESOURCE_FISH = true,
		RESOURCE_WHALE = true,
		RESOURCE_PEARLS = true,
		RESOURCE_CRAB = true,
		RESOURCE_ARTIFACTS = true,
		RESOURCE_HIDDEN_ARTIFACTS = true,
		RESOURCE_JEWELRY = true,
		RESOURCE_PORCELAIN = true,
	};

	for row in GameInfo.Resources() do
		if row and row.ID ~= nil and row.Type and not skipTypes[row.Type] then
			local cls = row.ResourceClassType or "";
			if cls == "RESOURCECLASS_BONUS" then
				table.insert(bonusLand, row.ID);
			elseif cls == "RESOURCECLASS_RUSH" or cls == "RESOURCECLASS_MODERN" then
				table.insert(strategicLand, { id = row.ID, rtype = row.Type });
			elseif cls == "RESOURCECLASS_LUXURY" then
				if (row.Happiness or 0) > 0 and not row.OnlyMinorCiv then
					table.insert(luxuryLand, row.ID);
				end
			end
		end
	end

	return bonusLand, strategicLand, luxuryLand;
end

local function NormalizeStartPlot(plot)
	local tGrass = GetTerrainID("TERRAIN_GRASS", TerrainTypes.TERRAIN_GRASS);
	plot:SetPlotType(PlotTypes.PLOT_LAND, false, false);
	plot:SetTerrainType(tGrass, false, false);
	plot:SetFeatureType(-1);
	plot:SetImprovementType(-1);
end

local function EnsureWalkableRing(cx, cy, iW, iH)
	local tGrass = GetTerrainID("TERRAIN_GRASS", TerrainTypes.TERRAIN_GRASS);
	local passable = 0;
	for dy = -1, 1 do
		for dx = -1, 1 do
			if not (dx == 0 and dy == 0) then
				local nx = cx + dx;
				local ny = cy + dy;
				if Map.IsWrapX() then nx = (nx + iW) % iW; end
				if nx >= 0 and nx < iW and ny >= 0 and ny < iH then
					local np = Map.GetPlot(nx, ny);
					if np then
						local pt = np:GetPlotType();
						if pt == PlotTypes.PLOT_LAND or pt == PlotTypes.PLOT_HILLS then
							passable = passable + 1;
						end
					end
				end
			end
		end
	end
	if passable < 3 then
		for dy = -1, 1 do
			for dx = -1, 1 do
				if not (dx == 0 and dy == 0) then
					local nx = cx + dx;
					local ny = cy + dy;
					if Map.IsWrapX() then nx = (nx + iW) % iW; end
					if nx >= 0 and nx < iW and ny >= 0 and ny < iH then
						local np = Map.GetPlot(nx, ny);
						if np and (np:GetPlotType() == PlotTypes.PLOT_MOUNTAIN or np:GetPlotType() == PlotTypes.PLOT_OCEAN) then
							np:SetPlotType(PlotTypes.PLOT_LAND, false, false);
							np:SetTerrainType(tGrass, false, false);
						end
					end
				end
			end
		end
	end
end

local function PickBalancedStartPlot(targetX, targetY, iW, iH, occupied, minDist)
	local bestPlot = nil;
	local bestScore = -1e9;

	local marginX = (iW >= 16) and 2 or 1;
	local marginY = (iH >= 16) and 2 or 1;
	if iW >= 40 then marginX = 4; end
	if iH >= 24 then marginY = 4; end

	for y = marginY, iH - 1 - marginY do
		for x = marginX, iW - 1 - marginX do
			local p = Map.GetPlot(x, y);
			if p and p:GetPlotType() ~= PlotTypes.PLOT_OCEAN and p:GetPlotType() ~= PlotTypes.PLOT_MOUNTAIN then
				local closest = 999;
				for _, occ in ipairs(occupied) do
					local d = Map.PlotDistance(x, y, occ.x, occ.y);
					if d < closest then closest = d; end
				end
				local distToTarget = Map.PlotDistance(x, y, targetX, targetY);
				local score = -distToTarget * 2.0 + math.min(closest, minDist) * 5.0;
				if closest < minDist then
					score = score - (minDist - closest) * 50.0;
				end
				if p:IsRiver() then
					score = score + 1.5;
				end
				if score > bestScore then
					bestScore = score;
					bestPlot = p;
				end
			end
		end
	end

	-- Absolute fallback if map is extremely small/crowded
	if not bestPlot then
		bestPlot = Map.GetPlot(ClampInt(targetX, 1, iW - 2), ClampInt(targetY, 1, iH - 2));
	end
	return bestPlot;
end

local function PlaceNearbyResource(cx, cy, iW, iH, resID, qty)
	if not resID or resID < 0 then return false; end
	local cands = {};
	for dy = -2, 2 do
		for dx = -2, 2 do
			local nx = cx + dx;
			local ny = cy + dy;
			if Map.IsWrapX() then nx = (nx + iW) % iW; end
			if nx >= 0 and nx < iW and ny >= 0 and ny < iH then
				local d = Map.PlotDistance(cx, cy, nx, ny);
				if d >= 1 and d <= 2 then
					local p = Map.GetPlot(nx, ny);
					if p and (p:GetPlotType() == PlotTypes.PLOT_LAND or p:GetPlotType() == PlotTypes.PLOT_HILLS) then
						if p:GetResourceType(-1) == -1 then
							table.insert(cands, p);
						end
					end
				end
			end
		end
	end
	if #cands == 0 then return false; end
	local pick = cands[1 + Map.Rand(#cands, "ArenaStartRes")];
	pick:SetResourceType(resID, qty);
	return true;
end

function StartPlotSystem()
	local iW, iH = Map.GetGridSize();
	g_MajorStarts = {};

	local maxMajors = (GameDefines and GameDefines.MAX_MAJOR_CIVS) or 22;
	local maxPlayers = (GameDefines and GameDefines.MAX_CIV_PLAYERS) or 63;

	local activeMajors = {};
	for i = 0, maxMajors - 1 do
		local p = Players[i];
		if p and p:IsEverAlive() then
			table.insert(activeMajors, i);
		end
	end

	local activeMinors = {};
	for i = maxMajors, maxPlayers - 1 do
		local p = Players[i];
		if p and p:IsEverAlive() then
			table.insert(activeMinors, i);
		end
	end

	local occupied = {};
	local nMaj = #activeMajors;
	local minMajDist = math.max(3, math.floor(math.min(iW, iH) / math.max(2, math.ceil(math.sqrt(math.max(1, nMaj))))));
	local baseAngle = (Map.Rand(360, "ArenaRingAngle") / 360.0) * 2.0 * math.pi;

	local rx = math.max(2.0, (iW - 4) * 0.36);
	local ry = math.max(2.0, (iH - 4) * 0.36);
	local midX = (iW - 1) * 0.5;
	local midY = (iH - 1) * 0.5;

	for idx, pid in ipairs(activeMajors) do
		local theta = baseAngle + ((idx - 1) * 2.0 * math.pi) / math.max(1, nMaj);
		local tx = ClampInt(math.floor(midX + rx * math.cos(theta) + 0.5), 1, iW - 2);
		local ty = ClampInt(math.floor(midY + ry * math.sin(theta) + 0.5), 1, iH - 2);

		local startPlot = PickBalancedStartPlot(tx, ty, iW, iH, occupied, minMajDist);
		if startPlot then
			NormalizeStartPlot(startPlot);
			EnsureWalkableRing(startPlot:GetX(), startPlot:GetY(), iW, iH);
			Players[pid]:SetStartingPlot(startPlot);
			local entry = { pid = pid, x = startPlot:GetX(), y = startPlot:GetY() };
			table.insert(occupied, entry);
			table.insert(g_MajorStarts, entry);
		end
	end

	-- Place City-States maximally far from existing starts
	for _, pid in ipairs(activeMinors) do
		local bestPlot = nil;
		local bestMinDist = -1;
		for y = 1, iH - 2 do
			for x = 1, iW - 2 do
				local p = Map.GetPlot(x, y);
				if p and (p:GetPlotType() == PlotTypes.PLOT_LAND or p:GetPlotType() == PlotTypes.PLOT_HILLS) then
					local closest = 999;
					for _, occ in ipairs(occupied) do
						local d = Map.PlotDistance(x, y, occ.x, occ.y);
						if d < closest then closest = d; end
					end
					if closest > bestMinDist then
						bestMinDist = closest;
						bestPlot = p;
					end
				end
			end
		end
		if bestPlot then
			NormalizeStartPlot(bestPlot);
			EnsureWalkableRing(bestPlot:GetX(), bestPlot:GetY(), iW, iH);
			Players[pid]:SetStartingPlot(bestPlot);
			table.insert(occupied, { pid = pid, x = bestPlot:GetX(), y = bestPlot:GetY() });
		end
	end

	-- Place balanced resources around every major start + scatter across map
	local bonusLand, strategicLand, luxuryLand = CollectResourcePools();

	-- Identify Horses/Iron for early strategic balance
	local earlyStrats = {};
	for _, st in ipairs(strategicLand) do
		if st.rtype == "RESOURCE_HORSE" or st.rtype == "RESOURCE_IRON" then
			table.insert(earlyStrats, st.id);
		end
	end
	if #earlyStrats == 0 then
		for _, st in ipairs(strategicLand) do
			table.insert(earlyStrats, st.id);
		end
	end

	for sIdx, s in ipairs(g_MajorStarts) do
		if #bonusLand > 0 then
			local b1 = bonusLand[1 + ((sIdx - 1) % #bonusLand)];
			PlaceNearbyResource(s.x, s.y, iW, iH, b1, 1);
			if iW >= 12 then
				local b2 = bonusLand[1 + Map.Rand(#bonusLand, "ArenaBonus2")];
				PlaceNearbyResource(s.x, s.y, iW, iH, b2, 1);
			end
		end
		if #luxuryLand > 0 then
			local lux = luxuryLand[1 + ((sIdx - 1) % #luxuryLand)];
			PlaceNearbyResource(s.x, s.y, iW, iH, lux, 1);
		end
		if #earlyStrats > 0 then
			local stID = earlyStrats[1 + ((sIdx - 1) % #earlyStrats)];
			PlaceNearbyResource(s.x, s.y, iW, iH, stID, 4);
		end
	end

	-- Scatter additional balanced resources across interior of the arena
	local mapArea = iW * iH;
	local scatterCount = ClampInt(math.floor(mapArea / 24), 4, 140);
	for idx = 1, scatterCount do
		local x = Map.Rand(iW, "ArenaScatX");
		local y = Map.Rand(iH, "ArenaScatY");
		local p = Map.GetPlot(x, y);
		if p and (p:GetPlotType() == PlotTypes.PLOT_LAND or p:GetPlotType() == PlotTypes.PLOT_HILLS) then
			if p:GetResourceType(-1) == -1 and not IsNearAnyStart(x, y, 0) then
				local roll = idx % 5;
				if roll == 0 and #luxuryLand > 0 then
					p:SetResourceType(luxuryLand[1 + Map.Rand(#luxuryLand, "ArenaScatLux")], 1);
				elseif roll == 1 and #strategicLand > 0 then
					local st = strategicLand[1 + Map.Rand(#strategicLand, "ArenaScatStrat")];
					p:SetResourceType(st.id, 4);
				elseif #bonusLand > 0 then
					p:SetResourceType(bonusLand[1 + Map.Rand(#bonusLand, "ArenaScatBonus")], 1);
				end
			end
		end
	end

	Map.RecalculateAreas();
end

------------------------------------------------------------------------------
-- Standalone Fallback GenerateMap() if MapGenerator.lua was not included
------------------------------------------------------------------------------

if not GenerateMap then
	function GenerateMap()
		GeneratePlotTypes();
		GenerateTerrain();
		AddRivers();
		AddLakes();
		AddFeatures();
		StartPlotSystem();
		AddGoodies();
		Map.RecalculateAreas();
	end
end
