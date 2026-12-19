-- Texture replacement for MTA/GTA SA built-in ID 287 (army).
-- For the smaller version, change the filename below to army_Realistic_1024.txd.
local texture
addEventHandler("onClientResourceStart", resourceRoot, function()
    texture = engineLoadTXD("army_Realistic_2048.txd")
    if not texture then
        outputDebugString("ID287 Realistic: could not load TXD", 1)
        return
    end
    if not engineImportTXD(texture, 287) then
        outputDebugString("ID287 Realistic: could not import TXD", 1)
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, function()
    if texture then engineRestoreModel(287) end
end)
