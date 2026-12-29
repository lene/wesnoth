-- Messages go out on stdout, one "RL {json}" line each. Replies come in as a Lua table
-- read from a named pipe; opening the pipe blocks until the policy has answered.
--   start, map, stats, recruit   context, sent before the first obs that needs it and again when it changes
--   obs                          asks for an action, unless demo is set. `menu` has the right-click actions of the
--                                scenario on hexes next to our units: x, y, id and text
--   choice                       asks for the number of an option (story choice, other dialog or level-up); `state` is
--                                what the side sees at that moment, without the possible moves and attacks
--   died                         the side has seen an enemy die
--   heard                        a message of the story, without a choice
--   res                          result of the last action
--   demo                         an action of the built-in AI, taken in the obs just before it
--   weapon                       the weapon used in the attack just before, if the demo left it open
--   end                          victory or defeat
--   error                        a bug in this add-on
local DIR = "~add-ons/rl_bridge/"
local M = {}
local settings = wesnoth.dofile(DIR .. "settings.lua")
local json = wesnoth.require(DIR .. "json.lua")
local observe = wesnoth.require(DIR .. "observe.lua")
local count = { lost = 0, killed = 0, levelups = 0, recruited = 0 }
local sent = {} -- what the policy already knows

local function send(t) std_print("RL " .. json(t)) end
local function ask(t)
	send(t)
	return wesnoth.dofile(DIR .. "pipe.lua")
end

-- Wesnoth only logs Lua errors and plays on. Report them, so that the Python side can stop.
local function guarded(f)
	return function(...)
		local r = table.pack(xpcall(f, debug.traceback, ...))
		if not r[1] then
			send { t = "error", message = tostring(r[2]) }
			error(r[2], 0)
		end
		return table.unpack(r, 2, r.n)
	end
end

local function player_sides()
	if settings.sides then return settings.sides end
	local out = {}
	for i, s in ipairs(wesnoth.sides) do
		if s.controller == "human" then out[#out + 1] = i end
	end
	return out
end

local function is_player(side)
	for _, n in ipairs(player_sides()) do if n == side then return true end end
	return false
end

-- A cheap fingerprint of the things that change unit stats during a turn (level-ups, picked up items).
local function fingerprint(u, turn, map_no)
	local f = { turn, map_no, u.type, u.max_hitpoints, u.max_moves }
	for _, a in ipairs(u.attacks) do f[#f + 1] = a.damage * 100 + a.number end
	return table.concat(f, "/")
end

local function send_type(id)
	if sent.recruit[id] then return end
	sent.recruit[id] = true
	local r = observe.recruit_stats(id)
	r.t, r.type = "recruit", id
	send(r)
end

-- Whether an item that we sent is no longer there, because a unit has just taken it.
local function item_gone(map)
	for _, known in ipairs(map.items) do
		local there = false
		for _, item in ipairs(wesnoth.interface.get_items(known[1], known[2])) do
			there = there or (item.image or item.halo) == known[3]
		end
		if not there then return true end
	end
	return false
end

-- Sends the context that has changed and returns the state itself.
local function prepare_state(side, without_actions)
	if sent.side ~= side then sent = { side = side, units = {}, recruit = {}, map_no = 0 } end
	local s = wesnoth.sides[side]
	local map_key = wesnoth.current.map.data .. (s.shroud and s.shroud_data or "")
	if map_key ~= sent.map_key or sent.map_turn ~= wesnoth.current.turn or item_gone(sent.map) then
		local map = observe.map(side)
		sent.map_key, sent.map_turn = map_key, wesnoth.current.turn
		local text = json(map)
		if text ~= sent.map_text then
			sent.map, sent.map_text, sent.map_no = map, text, sent.map_no + 1
			send(map)
		end
	end
	for _, u in ipairs(observe.visible_units(side)) do
		local old = sent.units[u.id] or {}
		local key = fingerprint(u, wesnoth.current.turn, sent.map_no)
		if old.key ~= key then
			local stats = observe.unit_stats(u, sent.map.types)
			local text = json(stats)
			if old.text ~= text then
				stats.t, stats.id = "stats", u.id
				send(stats)
			end
			sent.units[u.id] = { key = key, text = text }
		end
	end
	for _, id in ipairs(observe.recruits(side)) do send_type(id) end
	return observe.state(side, sent.map, without_actions)
end

-- Right-click actions that the scenario offers: menus[i] = { id, text, show_if, filter }
local menus = {}
local COMMAND = "rl_bridge_menu"

local function remember_menus()
	local actions = wesnoth.wml_actions
	local set, clear = actions.set_menu_item, actions.clear_menu_item
	local function find(id)
		for i, m in ipairs(menus) do if m.id == id then return i, m end end
	end
	actions.set_menu_item = function(cfg)
		set(cfg)
		local _, m = find(cfg.id)
		if not m then
			m = { id = cfg.id }
			menus[#menus + 1] = m
		end
		-- like the engine: what is not given stays as it was, and the conditions are for later
		if cfg.description then m.text = tostring(cfg.description):gsub("<[^>]*>", "") end
		if cfg.use_hotkey then m.hidden = cfg.use_hotkey == "only" end
		if cfg.synced ~= nil then m.unsynced = cfg.synced == false end -- shows something, but cannot change the game
		local literal = wml.literal(cfg)
		m.show_if = wml.get_child(literal, "show_if") or m.show_if
		m.filter = wml.get_child(literal, "filter_location") or m.filter
	end
	actions.clear_menu_item = function(cfg)
		clear(cfg)
		for id in tostring(cfg.id):gmatch("[^,]+") do
			local i = find((id:gsub("^%s+", ""):gsub("%s+$", "")))
			if i then table.remove(menus, i) end
		end
	end
end

-- What a right-click on the hexes at and next to our units offers. Others are left out, because there can be hundreds.
local function menu_choices(side)
	local out, seen = {}, {}
	if #menus == 0 then return nil end
	local x1, y1 = wml.variables.x1, wml.variables.y1
	local function look(x, y)
		local key = x * 1000 + y
		if seen[key] or not wesnoth.current.map:on_board(x, y) or observe.shrouded(side, x, y) then return end
		seen[key] = true
		wml.variables.x1, wml.variables.y1 = x, y
		for _, m in ipairs(menus) do
			if not m.hidden and not m.unsynced and (not m.show_if or wml.eval_conditional(wml.tovconfig(m.show_if)))
				and (not m.filter or wesnoth.map.matches(x, y, wml.tovconfig(m.filter))) then
				out[#out + 1] = { x, y, m.id, m.text or "" }
			end
		end
	end
	for _, u in ipairs(wesnoth.units.find_on_map { side = side }) do
		look(u.x, u.y)
		for _, a in ipairs { wesnoth.map.get_adjacent_hexes(u.x, u.y) } do look(a[1], a[2]) end
	end
	wml.variables.x1, wml.variables.y1 = x1, y1
	return #out > 0 and out or nil
end

local function send_state(side, extra)
	local obs = prepare_state(side)
	obs.menu = menu_choices(side)
	if settings.audit then obs.hidden, obs.leaked = observe.count_leaks(side, obs) end
	for k, v in pairs(extra or {}) do obs[k] = v end
	send(obs)
end

-- weapon: number from 1, or nil to let the engine choose
local function act(ai, a)
	local kind = a[1]
	if kind == "move" then return ai.move(a[2], a[3], a[4], a[5])
	elseif kind == "attack" then return ai.attack(a[2], a[3], a[4], a[5], a[6])
	elseif kind == "recruit" then return ai.recruit(a[2], a[3], a[4])
	elseif kind == "recall" then return ai.recall(a[2], a[3], a[4])
	elseif kind == "stop" then return ai.stopunit_moves(a[2], a[3])
	elseif kind == "menu" then
		wesnoth.sync.invoke_command(COMMAND, { id = a[2], x = a[3], y = a[4] })
		return { ok = true, status = "" }
	end
	error("unknown action " .. tostring(kind))
end

M.play_turn = guarded(function(ai)
	local side = wesnoth.current.side
	while true do
		send_state(side)
		local a = wesnoth.dofile(DIR .. "pipe.lua")
		if a[1] == "end" then return end
		if settings.delay_ms > 0 then wesnoth.interface.delay(settings.delay_ms) end
		local ok, res = pcall(act, ai, a)
		send { t = "res", ok = ok and res.ok, status = ok and res.status or tostring(res) }
	end
end)

-- What the side sees when it has to choose. Choices can also come up during another side's turn.
local function add_state(choice)
	local side = wesnoth.current.side
	if not is_player(side) then side = player_sides()[1] end
	choice.state = prepare_state(side, true)
end

-- Answers a story choice or another dialog.
local function decide(choice)
	choice.t = "choice"
	if settings.mode == "policy" then add_state(choice) end
	-- The built-in AI cannot answer dialogs, so its choices are random.
	local n = settings.mode == "record" and mathx.random(#choice.options) or ask(choice)[1]
	if settings.gui then
		wesnoth.interface.add_chat_message("RL bridge", (choice.message or "") .. " -> " .. choice.options[n])
	end
	return n
end

-- Called by the engine when a unit of ours can level up in more than one way.
M.choose_advancement = guarded(function(x, y)
	local u = wesnoth.units.get(x, y)
	if #u.advances_to < 2 then return u.advances_to[1] or "" end
	local options = u.advances_to
	local choice = { t = "choice", kind = "advancement", unit = u.id, options = options }
	add_state(choice)
	for _, id in ipairs(options) do send_type(id) end -- the level-up window shows what they can do
	return options[ask(choice)[1]]
end)

-- The built-in AI also "stops" units that have no moves left. That is no decision.
local function stay(x, y)
	local u = wesnoth.units.get(x, y)
	return u and u.moves > 0 and { "stop", x, y } or nil
end

-- Turns the engine's description of an AI action into the form the policy uses.
local function parse_action(text)
	local kind = text:match("^ *(%a+ ?%a*) by side") or text:match("^ *(%a+)")
	local n = {}
	for x, y in text:gmatch("location (%-?%d+),(%-?%d+)") do n[#n + 1] = tonumber(x); n[#n + 1] = tonumber(y) end
	if kind == "full move" or kind == "partial move" then
		if n[1] == n[3] and n[2] == n[4] then return stay(n[1], n[2]) end
		return { "move", n[1], n[2], n[3], n[4] }
	elseif kind == "stopunit" then
		return text:find("remove movement") and stay(n[1], n[2]) or nil
	elseif kind == "attack" then
		local w = tonumber(text:match("using weapon (%-?%d+)"))
		return { "attack", n[1], n[2], n[3], n[4], w >= 0 and w + 1 or nil }
	elseif kind == "recruitment" then
		return { "recruit", text:match("unit type %[(.-)%]"), n[1], n[2] }
	elseif kind == "recall" then
		return { "recall", text:match("unit id %[(.-)%]"), n[1], n[2] }
	end
end

local function on(event, action)
	wesnoth.game_events.add { name = event, id = "rl_" .. event:gsub(" ", "_"), first_time_only = false, action = guarded(action) }
end

-- For watching replays one after the other: says when one is over. The story appears as chat lines, which need no click
-- and vanish after two moves.
function M.watch()
	for _, result in ipairs { "victory", "defeat" } do
		on(result, function() send { t = "end", result = result, turn = wesnoth.current.turn } end)
	end
	if settings.story then return end
	local narration, moves = gui.show_narration, 0
	gui.show_narration = function(msg, options, input)
		if input or options and #options > 0 then return narration(msg, options, input) end
		moves = 0
		wesnoth.interface.add_chat_message(tostring(msg.title or ""), tostring(msg.message or ""))
		return 0, ""
	end
	on("moveto", function()
		moves = moves + 1
		if moves == 2 then wesnoth.interface.clear_chat_messages() end
	end)
end

-- Runs when a game starts and when it is loaded.
M.preload = guarded(function()
	-- Replays contain this command, so it is needed for watching them, too.
	wesnoth.custom_synced_commands[COMMAND] = function(cfg)
		wesnoth.game_events.fire("menu item " .. cfg.id, cfg.x, cfg.y)
	end
	if settings.mode == "off" then return end
	if settings.mode == "watch" then return M.watch() end
	remember_menus()
	-- Scenarios pause for effect, for example after highlighting a hex. Nobody is watching.
	if not settings.gui then wesnoth.interface.delay = function() end end
	for _, result in ipairs { "victory", "defeat" } do
		on(result, function()
			send { t = "end", result = result, turn = wesnoth.current.turn, lost = count.lost, killed = count.killed,
				next = wesnoth.scenario.next, levelups = count.levelups, recruited = count.recruited }
		end)
	end
	on("die", function()
		local ctx = wesnoth.current.event_context
		local u = wesnoth.units.get(ctx.x1, ctx.y1)
		if not u then return end
		if is_player(u.side) then
			count.lost = count.lost + 1
		else
			local by = ctx.x2 and wesnoth.units.get(ctx.x2, ctx.y2)
			if by and is_player(by.side) then count.killed = count.killed + 1 end
			for _, side in ipairs(player_sides()) do
				if wesnoth.sides.is_enemy(side, u.side) and not observe.fogged(side, u.x, u.y) then
					send { t = "died", id = u.id }
					break
				end
			end
		end
	end)
	on("post advance", function()
		local ctx = wesnoth.current.event_context
		local u = wesnoth.units.get(ctx.x1, ctx.y1)
		if u and is_player(u.side) then count.levelups = count.levelups + 1 end
	end)
	on("recruit", function()
		if is_player(wesnoth.current.side) then count.recruited = count.recruited + 1 end
	end)
	if settings.mode == "record" then
		local weapon_missing = false
		on("ai action", function()
			local side = wesnoth.current.side
			if not is_player(side) then return end
			local data = wml.get_child(wesnoth.current.event_context, "data")
			local a = parse_action(data.description)
			if a then
				send_state(side, { demo = true })
				send { t = "demo", action = a }
				weapon_missing = a[1] == "attack" and not a[6]
			end
		end)
		-- The built-in AI usually leaves the choice of weapon to the engine, which makes it just before the attack.
		on("attack", function()
			local ctx = wesnoth.current.event_context
			if not weapon_missing or not is_player(wesnoth.current.side) then return end
			weapon_missing = false
			local u, used = wesnoth.units.get(ctx.x1, ctx.y1), wml.get_child(ctx, "weapon")
			for i, w in ipairs(u.attacks) do
				if w.name == used.name and w.range == used.range and w.type == used.type then
					send { t = "weapon", number = i }
					return
				end
			end
		end)
		on("side turn end", function()
			if not is_player(wesnoth.current.side) then return end
			send_state(wesnoth.current.side, { demo = true })
			send { t = "demo", action = { "end" } }
		end)
	end
	-- Without graphics nobody else can answer dialogs. In the normal UI, a person can when the built-in AI plays.
	if settings.mode == "policy" or not settings.gui then
		wesnoth.require(DIR .. "dialogs.lua").hook(decide, guarded, settings.gui, function(title, message)
			send { t = "heard", title = title, message = message }
		end)
	end
end)

M.init = guarded(function()
	if settings.mode == "off" or settings.mode == "watch" then return end
	if settings.easier then wesnoth.require(DIR .. "easier.lua").apply(settings.easier, settings.ease) end
	local sides = {}
	for i, s in ipairs(wesnoth.sides) do
		sides[i] = { side = i, controller = s.controller, fog = s.fog, shroud = s.shroud }
	end
	send { t = "start", scenario = wesnoth.scenario.id, name = wesnoth.scenario.name, sides = sides,
		player_sides = player_sides(), difficulty = wesnoth.scenario.difficulty }
	for _, n in ipairs(player_sides()) do
		if settings.mode == "policy" then
			wesnoth.sides[n]:switch_ai { wml.tag.ai {
				wml.tag.stage { engine = "lua", name = "rl",
					code = [[wesnoth.require("~add-ons/rl_bridge/bridge.lua").play_turn(ai)]] },
				wml.tag.aspect { id = "advancements", wml.tag.facet { engine = "lua",
					code = [[return wesnoth.require("~add-ons/rl_bridge/bridge.lua").choose_advancement]] } } } }
		end
		-- The side must stay "human": victory checks and scenario scripts depend on it.
		-- proxy_controller needs our engine patch. Without it, type ":droid N on" in the game.
		if not pcall(function() wesnoth.sides[n].proxy_controller = "ai" end) then
			wesnoth.interface.add_chat_message("RL bridge", "Type  :droid " .. n .. " on  to hand this side to the program")
		end
	end
end)

return M
