-- Open the live monitor & history window in default browser

local LrHttp = import 'LrHttp'
local LrPrefs = import 'LrPrefs'

local prefs = LrPrefs.prefsForPlugin()
local baseUrl = (prefs.serverUrl and prefs.serverUrl ~= '') and prefs.serverUrl or 'http://127.0.0.1:8765'
baseUrl = baseUrl:gsub('/+$', '')

LrHttp.openUrlInBrowser(baseUrl .. '/monitor')
