-- Plugin Manager settings section for BirdCull

local LrView = import 'LrView'
local LrPrefs = import 'LrPrefs'
local LrHttp = import 'LrHttp'
local LrTasks = import 'LrTasks'
local LrDialogs = import 'LrDialogs'
local LrColor = import 'LrColor'
local Json = require 'Json'

local function sectionsForTopOfDialog(f, propertyTable)
    local prefs = LrPrefs.prefsForPlugin()
    if not prefs.serverUrl or prefs.serverUrl == '' then
        prefs.serverUrl = 'http://127.0.0.1:8765'
    end

    return {
        {
            title = 'BirdCull 本地 AI 服务设置',
            synopsis = LrView.bind { key = 'serverUrl', bind_to_object = prefs },

            f:row {
                spacing = f:control_spacing(),
                f:static_text {
                    title = '本地服务地址:',
                    alignment = 'right',
                    width = 110,
                },
                f:edit_field {
                    value = LrView.bind { key = 'serverUrl', bind_to_object = prefs },
                    width_in_chars = 32,
                },
                f:push_button {
                    title = '测试连接',
                    action = function()
                        LrTasks.startAsyncTask(function()
                            local ok, err = LrTasks.pcall(function()
                                local url = (prefs.serverUrl or 'http://127.0.0.1:8765'):gsub('/+$', '') .. '/health'
                                local body = LrHttp.get(url, {}, 5)
                                if not body then
                                    LrDialogs.message(
                                        '无法连接本地服务',
                                        '请确认已安装后台自启（scripts/install_autostart.sh）或手动启动 scripts/启动BirdCull服务.command。',
                                        'warning'
                                    )
                                    return
                                end
                                local data = Json.decode(body)
                                if data and data.ok then
                                    local msg = string.format(
                                        '服务版本: %s\nYOLO11 分割模型: %s\n鸟眼关键点模型: %s\n默认本地 VLM: %s',
                                        tostring(data.version or '0.1.0'),
                                        data.yolo_ready and '已就绪' or '未下载',
                                        data.keypoint_ready and '已就绪' or '未下载（将回退分割锐度）',
                                        tostring(data.default_vlm or '')
                                    )
                                    LrDialogs.message('BirdCull 本地 AI 服务正常', msg, 'info')
                                else
                                    LrDialogs.message('服务返回异常', tostring(body), 'warning')
                                end
                            end)
                            if not ok then
                                LrDialogs.message('BirdCull 测试连接异常', tostring(err), 'critical')
                            end
                        end)
                    end,
                },
            },
            f:row {
                f:static_text {
                    title = '说明：所有 AI 推理 100% 在本机运行，不上传原图，也不修改原始 RAW 文件。',
                    text_color = LrColor(0.45, 0.45, 0.45),
                },
            },
        },
    }
end

return {
    sectionsForTopOfDialog = sectionsForTopOfDialog,
}
