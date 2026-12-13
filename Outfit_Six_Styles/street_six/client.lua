-- Each TXD replaces the corresponding original model for clients running this resource.
local ids = {115, 102, 180, 177, 176, 305}
local loaded, imported = {}, {}
local function cleanup()
    for _, id in ipairs(ids) do
        if imported[id] then engineRestoreModel(id); imported[id] = nil end
        if isElement(loaded[id]) then destroyElement(loaded[id]) end
        loaded[id] = nil
    end
end
addEventHandler("onClientResourceStart", resourceRoot, function()
    for _, id in ipairs(ids) do
        local txd = engineLoadTXD("txd/" .. id .. ".txd")
        if not txd then
            outputDebugString("street_six: failed to load TXD for " .. id, 1)
        else
            loaded[id] = txd
            if engineImportTXD(txd, id) then
                imported[id] = true
            else
                outputDebugString("street_six: failed to import TXD for " .. id, 1)
                destroyElement(txd)
                loaded[id] = nil
            end
        end
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, cleanup)
