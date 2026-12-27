-- Turns every dialog that asks the player something into a plain list of options.
-- decide(choice) gets { kind, title, message, options } and returns the number of an option.
-- heard(title, message) gets the messages of the story that leave nothing to choose.
local M = {}

local function plain(text)
	return (tostring(text or ""):gsub("<[^>]*>", ""):gsub("%s+", " "):gsub("^ ", ""):gsub(" $", ""))
end

-- A stand-in for a dialog and its widgets. It accepts whatever a scenario's Lua code
-- sets, and remembers labels and list items, so that we can read them afterwards.
local inside = setmetatable({}, { __mode = "k" })
local function widget()
	local w = { children = {}, props = {}, items = {}, order = {} }
	local proxy = setmetatable({}, {
		__index = function(_, k)
			if w.props[k] ~= nil then return w.props[k] end
			if type(k) == "number" then return w.items[k] end
			if k == "item_count" then return #w.items end
			if k == "selected_index" then return 1 end
			if k == "add_item" or k == "add_item_of_type" then
				return function()
					w.items[#w.items + 1] = widget()
					return w.items[#w.items]
				end
			end
			if k == "focus" or k == "close" or k == "set_canvas" then return function() end end
			if not w.children[k] then
				w.children[k] = widget()
				w.order[#w.order + 1] = k
			end
			return w.children[k]
		end,
		__newindex = function(_, k, v) w.props[k] = v end,
	})
	inside[proxy] = w
	return proxy
end

-- All texts in a widget, without image paths.
local function texts(proxy, out)
	local w = inside[proxy]
	local label = w.props.label and tostring(w.props.label)
	if label and label ~= "" and not label:find("%.png") and not label:find("%.webp") then out[#out + 1] = plain(label) end
	for _, k in ipairs(w.order) do texts(w.children[k], out) end
	return out
end

local function find_list(proxy)
	local w = inside[proxy]
	if #w.items > 0 then return proxy end
	for _, k in ipairs(w.order) do
		local found = find_list(w.children[k])
		if found then return found end
	end
end

-- Buttons that close the dialog: { { id, label, value } }
local BY_NAME = { ok = -1, cancel = -2 }
local function find_buttons(cfg, out)
	for _, child in ipairs(cfg) do
		local tag, body = child[1], child[2]
		if tag == "button" then
			local value = tonumber(body.return_value) or BY_NAME[body.return_value_id] or BY_NAME[body.id]
			if value and value ~= 0 then out[#out + 1] = { id = body.id, label = body.label, value = value } end
		end
		find_buttons(body, out)
	end
	return out
end

local function show_dialog(decide, cfg, preshow, postshow)
	if type(cfg) == "userdata" then cfg = wml.literal(cfg) end
	local dialog, result = widget(), -1
	if preshow then preshow(dialog) end
	local list, buttons = find_list(dialog), find_buttons(cfg, {})
	local choice = { kind = "dialog", options = {} }
	if list then
		for i, item in ipairs(inside[list].items) do choice.options[i] = table.concat(texts(item, {}), ", ") end
		choice.options[#choice.options + 1] = "Cancel"
		local n = decide(choice)
		if n == #choice.options then
			result = -2
		else
			list.selected_index = n
			local changed = inside[list].props.on_modified
			if changed then changed() end
		end
	elseif #buttons > 1 then
		choice.message = table.concat(texts(dialog, {}), "\n")
		for i, b in ipairs(buttons) do
			local shown = b.id and inside[dialog[b.id]].props.label
			choice.options[i] = plain(shown or b.label or b.id)
		end
		result = buttons[decide(choice)].value
	elseif #buttons == 1 then
		result = buttons[1].value
	end
	if postshow then postshow(dialog) end
	return result
end

function M.hook(decide, guarded, gui_mode, heard)
	local narration, prompt = gui.show_narration, gui.show_prompt

	gui.show_narration = guarded(function(msg, options, input)
		if options and #options > 0 then
			local labels = {}
			for i, o in ipairs(options) do
				labels[i] = type(o) == "table" and plain(o.label or o.description or i) or plain(o)
			end
			return decide { kind = "story", title = plain(msg.title), message = plain(msg.message), options = labels },
				input and input.text or ""
		end
		heard(plain(msg.title), plain(msg.message))
		if gui_mode then return narration(msg, options, input) end
		return 0, input and input.text or ""
	end)

	gui.show_prompt = guarded(function(title, message, button, ...)
		local options = button and ({ yes_no = { "Yes", "No" }, ok_cancel = { "OK", "Cancel" } })[button:lower()]
		if options then
			return decide { kind = "dialog", title = plain(title), message = plain(message), options = options } == 1
		end
		if gui_mode then return prompt(title, message, button, ...) end
	end)

	gui.show_menu = guarded(function(items)
		local labels = {}
		for i, item in ipairs(items) do labels[i] = plain(item.label) end
		return decide { kind = "dialog", options = labels }
	end)

	gui.show_dialog = guarded(function(cfg, preshow, postshow) return show_dialog(decide, cfg, preshow, postshow) end)

	if not gui_mode then
		-- Games start with --campaign-skip-story, which also skips the messages of the first event. We want to hear them.
		wesnoth.interface.is_skipping_messages = function() return false end
		-- these only show something, and would wait forever for a click
		for _, name in ipairs { "show_help", "show_popup", "show_story", "show_inspector", "show_lua_console" } do
			gui[name] = function() end
		end
	end
end

return M
