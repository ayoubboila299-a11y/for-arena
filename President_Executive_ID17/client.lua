-- Fictional executive suit for the built-in GTA SA/MTA skin ID 17.
-- Stop other resources replacing ID 17 before starting this one.
local presidentTXD

addEventHandler("onClientResourceStart", resourceRoot, function()
    presidentTXD = engineLoadTXD("bmybu_President.txd")
    if not presidentTXD then
        outputDebugString("President ID17: failed to load TXD", 1)
        return
    end
    if not engineImportTXD(presidentTXD, 17) then
        outputDebugString("President ID17: failed to import TXD", 1)
    end
end)

addEventHandler("onClientResourceStop", resourceRoot, function()
    if presidentTXD then
        engineRestoreModel(17)
    end
end)
